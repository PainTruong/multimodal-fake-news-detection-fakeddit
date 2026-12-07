"""Ứng dụng phát hiện tin giả đa phương thức (ảnh + văn bản).
Mô hình: đặc trưng CLIP (đóng băng) + RA-Lite (truy xuất mẫu tương tự) + Logistic Regression,
được huấn luyện trên tập con của Fakeddit trong notebook Colab.

Chạy:  python app.py            (mở http://127.0.0.1:7860)
       python app.py --share    (tạo liên kết công khai tạm thời)
"""
import sys
import numpy as np

MODEL_FILE = "model_ra_lite.joblib"
_HX = {}


def ra_predict(pkg, v, t, n_show=3):
    """v, t: vector ảnh và văn bản CLIP đã chuẩn hóa L2 (512 chiều)."""
    Di, Dt, ytr, k = pkg["Di"], pkg["Dt"], pkg["ytr"], pkg["k"]
    if "Dx" not in _HX:
        _HX["Dx"] = np.hstack([Di, Dt])
    sim = 0.5 * (Di @ v + Dt @ t)
    idx = np.argsort(-sim)[:k]
    nb_x = _HX["Dx"][idx].mean(axis=0)
    z = np.concatenate([v, t, nb_x, [ytr[idx].mean()], [sim[idx].mean()]])[None, :]
    proba = pkg["clf"].predict_proba(z)[0]
    probs = {pkg["label_names"][int(c)]: float(p) for c, p in zip(pkg["clf"].classes_, proba)}
    neigh = [(pkg["titles"][i], pkg["label_names"][int(ytr[i])], float(sim[i])) for i in idx[:n_show]]
    return probs, neigh


def main():
    import joblib, torch, gradio as gr
    from transformers import CLIPModel, CLIPProcessor

    pkg = joblib.load(MODEL_FILE)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip = CLIPModel.from_pretrained(pkg["clip_name"]).to(device).eval()
    proc = CLIPProcessor.from_pretrained(pkg["clip_name"])

    @torch.no_grad()
    def embed(img, text):
        x = proc(text=[text], images=[img.convert("RGB")], return_tensors="pt",
                 padding=True, truncation=True, max_length=77).to(device)
        v = clip.visual_projection(clip.vision_model(pixel_values=x["pixel_values"]).pooler_output)
        t = clip.text_projection(clip.text_model(input_ids=x["input_ids"],
                                                 attention_mask=x["attention_mask"]).pooler_output)
        v = torch.nn.functional.normalize(v, dim=-1)[0].cpu().numpy().astype("float32")
        t = torch.nn.functional.normalize(t, dim=-1)[0].cpu().numpy().astype("float32")
        return v, t

    def predict(img, text):
        if img is None or not text or not text.strip():
            return None, "Hãy nhập **cả ảnh và văn bản** của bài đăng."
        v, t = embed(img, text.strip())
        probs, neigh = ra_predict(pkg, v, t)
        md = "**Các bài đăng giống nhất trong tập huấn luyện:**\n\n" + "\n".join(
            f"- ({lab}, độ giống {s:.2f}) {title}" for title, lab, s in neigh)
        md += ("\n\n*Lưu ý: kết quả chỉ mang tính tham khảo. Mô hình học từ Fakeddit (nhãn gán theo "
               "subreddit), không kiểm chứng sự thật của tin.*")
        return probs, md

    demo = gr.Interface(
        fn=predict,
        inputs=[gr.Image(type="pil", label="Ảnh của bài đăng"),
                gr.Textbox(lines=3, label="Tiêu đề / nội dung văn bản (nên dùng tiếng Anh)")],
        outputs=[gr.Label(num_top_classes=2, label="Kết quả dự đoán"), gr.Markdown()],
        title="Phát hiện tin giả đa phương thức (ảnh + văn bản)",
        description="CLIP + RA-Lite, huấn luyện trên tập con Fakeddit. Tiểu luận: Trương Quang Đại - 4651130008.",
        flagging_mode="never",
    )
    demo.launch(share="--share" in sys.argv)


if __name__ == "__main__":
    main()
