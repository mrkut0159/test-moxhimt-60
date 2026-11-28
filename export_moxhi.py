"""Xuất DanVP/MoxhiMT-60 (Marian zh->vi) sang ONNX int8 cho app RPG Dịch.
Tạo trong thư mục đích: encoder.onnx, decoder.onnx, tok.tsv, golden.txt. Dùng: python export_moxhi.py [thư_mục_đích]"""
import os
import sys

ID = "DanVP/MoxhiMT-60"
SAMPLES = ["他抬头看向远处的山门。", "你好，世界！", "“你是谁？”他冷冷地问道。", "第一章 少年出山", "他握紧手中的长剑，眼中闪过一丝杀意。"]


def write_tok(path, vocab, sp, unk, eos, pad, norm):
    """tok.tsv: dòng meta \\x01khóa<TAB>giá trị; dòng piece<TAB>id<TAB>điểm (điểm trống nếu không có trong source.spm)."""
    with open(path, "w", encoding="utf-8") as f:
        for k, v in (("unk", unk), ("eos", eos), ("pad", pad), ("norm", norm)):
            f.write(f"\x01{k}\t{v}\n")
        for piece, i in vocab.items():
            if "\t" in piece or "\n" in piece:
                continue
            s = sp.piece_to_id(piece)
            ok = s != sp.unk_id() and not sp.is_control(s) and not sp.is_unused(s)
            f.write(f"{piece}\t{i}\t{sp.get_score(s) if ok else ''}\n")


def main(out):
    import numpy as np
    import onnxruntime as ort
    import sentencepiece as spm
    import torch
    from huggingface_hub import hf_hub_download, list_repo_files
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoTokenizer, MarianMTModel

    files = list_repo_files(ID)
    print("Các file trong repo model:", files)
    tok = AutoTokenizer.from_pretrained(ID)
    assert type(tok).__name__ == "MarianTokenizer", f"Tokenizer là {type(tok).__name__}, script chỉ hỗ trợ MarianTokenizer"
    model = MarianMTModel.from_pretrained(ID).eval()
    cfg = model.config

    # tokenizer -> tok.tsv
    spm_path = hf_hub_download(ID, "source.spm")
    sp = spm.SentencePieceProcessor(model_file=spm_path)
    norm = "nfkc"
    try:
        from sentencepiece import sentencepiece_model_pb2 as pb
        m = pb.ModelProto()
        m.ParseFromString(open(spm_path, "rb").read())
        print("model_type (2 = BPE):", m.trainer_spec.model_type, "| normalizer:", m.normalizer_spec.name)
        assert m.trainer_spec.model_type == 2, "source.spm không phải BPE: tokenizer Kotlin sẽ sai"
        norm = "identity" if m.normalizer_spec.name == "identity" else "nfkc"
    except ImportError:
        print("Không đọc được proto của spm, giả định BPE + nfkc")
    write_tok(f"{out}/tok.tsv", tok.get_vocab(), sp, tok.unk_token_id, tok.eos_token_id, tok.pad_token_id, norm)

    class Enc(torch.nn.Module):
        def __init__(s, m):
            super().__init__()
            s.e = m.get_encoder()

        def forward(s, ids):
            return s.e(input_ids=ids).last_hidden_state

    class Dec(torch.nn.Module):  # logit của token kế tiếp; lm_head qua 3 chiều để thành MatMul (lượng tử hóa được)
        def __init__(s, m):
            super().__init__()
            s.m = m

        def forward(s, ids, h):
            x = s.m.model.decoder(input_ids=ids, encoder_hidden_states=h, use_cache=False).last_hidden_state[:, -1:]
            return (s.m.lm_head(x) + s.m.final_logits_bias)[:, 0]

    def export(mod, args, name, ins, outs, axes):
        raw = f"{out}/{name}.fp32.onnx"
        with torch.no_grad():
            torch.onnx.export(mod, args, raw, input_names=ins, output_names=outs, dynamic_axes=axes, opset_version=17)
        quantize_dynamic(raw, f"{out}/{name}.onnx", weight_type=QuantType.QInt8)
        os.remove(raw)
        size = os.path.getsize(f"{out}/{name}.onnx")
        print(f"{name}.onnx: {size / 1e6:.1f} MB")
        assert size < 95e6, "file quá lớn cho git (giới hạn 100 MB)"

    d = cfg.d_model
    ids = torch.tensor([[5, 6, 7, 8, cfg.eos_token_id]])
    export(Enc(model), (ids,), "encoder", ["ids"], ["h"], {"ids": {0: "b", 1: "s"}, "h": {0: "b", 1: "s"}})
    export(Dec(model), (torch.tensor([[cfg.pad_token_id, 5, 6]]), torch.randn(1, 5, d)), "decoder", ["ids", "h"], ["logits"],
           {"ids": {0: "b", 1: "t"}, "h": {0: "b", 1: "s"}, "logits": {0: "b"}})

    # kiểm: giải mã tham lam bằng ONNX int8 so với PyTorch fp32
    enc = ort.InferenceSession(f"{out}/encoder.onnx")
    dec = ort.InferenceSession(f"{out}/decoder.onnx")

    def onnx_greedy(text):
        src = np.array([tok(text, truncation=True, max_length=512).input_ids], dtype=np.int64)
        h = enc.run(["h"], {"ids": src})[0]
        seq = [cfg.pad_token_id]
        for _ in range(200):
            lg = dec.run(["logits"], {"ids": np.array([seq], dtype=np.int64), "h": h})[0][0]
            lg[cfg.pad_token_id] = -1e9
            n = int(lg.argmax())
            if n == cfg.eos_token_id:
                break
            seq.append(n)
        return tok.decode(seq[1:], skip_special_tokens=True)

    match = 0
    with open(f"{out}/golden.txt", "w", encoding="utf-8") as g:
        for t in SAMPLES:
            batch = tok(t, return_tensors="pt", truncation=True, max_length=512)
            with torch.no_grad():
                ref = tok.decode(model.generate(**batch, num_beams=1, max_length=200)[0], skip_special_tokens=True)
                beam = tok.decode(model.generate(**batch, num_beams=4, max_length=512)[0], skip_special_tokens=True)
            q = onnx_greedy(t)
            match += q == ref
            print(f"\n{t}\n  fp32 greedy: {ref}\n  int8 greedy: {q}\n  fp32 beam4 : {beam}")
            g.write(f"{t}\t{' '.join(map(str, batch['input_ids'][0].tolist()))}\t{beam}\t{q}\n")
    print(f"\nKhớp int8 và fp32 (greedy): {match}/{len(SAMPLES)}")
    assert any(onnx_greedy(t) for t in SAMPLES), "ONNX trả về rỗng: xuất hỏng"


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
