import csv
import hashlib
import html
import io
import json
import re
import unicodedata
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import ollama
import requests
import streamlit as st
from bs4 import BeautifulSoup
from ddgs import DDGS
from PIL import Image, ImageOps


APP_DIR = Path(__file__).parent
DATA_DIR = APP_DIR / "data"
UPLOAD_DIR = APP_DIR / "uploads"
SAVED_POSTS_FILE = DATA_DIR / "saved_posts.json"

DATA_DIR.mkdir(exist_ok=True)
UPLOAD_DIR.mkdir(exist_ok=True)

TEXT_MODEL = "qwen2.5:3b"
VISION_MODEL = "qwen2.5vl:3b"
WRITING_MODELS = [TEXT_MODEL, "qwen3:4b"]
PLANNING_CONTEXT_TOKENS = 8192
WEEK_PLAN_MAX_TOKENS = 4200
CAPTION_MAX_TOKENS = 3200
VISION_CONTEXT_TOKENS = 4096
VISION_RETRY_CONTEXT_TOKENS = 8192
VISION_MAX_IMAGE_SIDE = 768
VISION_JPEG_QUALITY = 85
GOOGLE_CUSTOM_SEARCH_URL = "https://www.googleapis.com/customsearch/v1"
PAGE_FETCH_LIMIT = 4
PAGE_TEXT_LIMIT = 1600
REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
    ),
    "Accept-Language": "vi,en;q=0.8",
}
SOCIAL_DOMAINS = {"facebook.com", "instagram.com", "tiktok.com", "threads.net"}
NEGATIVE_RESEARCH_TERMS = {
    "code",
    "sourcecode",
    "asp.net",
    "php",
    "do an",
    "đồ án",
    "file bao cao",
    "file báo cáo",
    "ban buon",
    "bán buôn",
    "ban si",
    "bán sỉ",
    "can si",
    "cần sỉ",
    "si le",
    "sỉ lẻ",
    "sida",
    "hang thung",
    "hàng thùng",
    "nguon hang",
    "nguồn hàng",
    "tong kho",
    "tổng kho",
    "tong si",
    "tổng sỉ",
    "wholesale",
    "nha cung cap",
    "nhà cung cấp",
    "tuyen dung",
    "tuyển dụng",
    "tuyen nhan vien",
    "tuyển nhân viên",
    "viec lam",
    "việc làm",
    "wiki",
    "download",
    "cho tot",
    "chợ tốt",
    "chotot",
    "mua ban 53",
    "website analysis",
    "seowebstat",
    "order taobao",
    "taobao",
}
POSITIVE_STYLE_TERMS = {
    "inbox",
    "ib",
    "san hang",
    "sẵn hàng",
    "chot",
    "chốt",
    "feedback",
    "review",
    "size",
    "freesize",
    "outfit",
    "mix do",
    "mix đồ",
    "phoi do",
    "phối đồ",
    "mau moi",
    "mẫu mới",
    "new arrival",
    "sale",
    "uu dai",
    "ưu đãi",
    "dat hang",
    "đặt hàng",
    "comment",
    "tu van",
    "tư vấn",
}
NEGATIVE_DOMAINS = {
    "sourcecodec.net",
    "github.com",
    "shewin.com",
    "chotot.com",
    "seowebstat.com",
    "taobao.com",
}


st.set_page_config(page_title="Social AI Planner", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

/* Global typography */
.stApp { font-family: 'Inter', sans-serif; }
h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; font-weight: 700 !important; letter-spacing: -0.02em !important; }
h1 { font-size: 2rem !important; }

/* ===== FB Post Simulation ===== */
.fb-post { padding: 0; }
.fb-profile-header {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 4px 0 10px 0;
}
.fb-avatar {
    width: 42px; height: 42px;
    border-radius: 50%;
    background: linear-gradient(135deg, #1877F2, #0d5bbd);
    display: flex; align-items: center; justify-content: center;
    color: #fff; font-weight: 700; font-size: 1rem;
    font-family: 'Space Grotesk', sans-serif;
    flex-shrink: 0;
}
.fb-avatar.ig { background: linear-gradient(135deg, #E1306C, #C13584, #833AB4); }
.fb-profile-info { line-height: 1.3; }
.fb-profile-name {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700; font-size: 0.95rem;
}
.fb-profile-meta {
    font-size: 0.75rem; color: #888;
    display: flex; align-items: center; gap: 6px;
}
.fb-caption {
    font-size: 0.94rem;
    line-height: 1.65;
    padding: 4px 0 8px 0;
    white-space: pre-wrap;
}

/* Platform badge pills */
.platform-badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.65rem;
    font-weight: 600;
    font-family: 'Space Grotesk', sans-serif;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}
.badge-fb { background: #e7f0fd; color: #1877F2; }
.badge-ig { background: #fce4ec; color: #C13584; }

/* Status pill */
.status-pill {
    display: inline-block;
    padding: 3px 12px;
    border-radius: 20px;
    font-size: 0.7rem;
    font-weight: 600;
    font-family: 'Space Grotesk', sans-serif;
    letter-spacing: 0.03em;
}
.status-approved { background: #d4edda; color: #155724; }
.status-draft { background: #fff3cd; color: #856404; }

/* Hashtag styling */
.hashtag-line {
    font-size: 0.88rem;
    font-weight: 500;
    color: #1877F2;
    letter-spacing: 0.01em;
    padding: 2px 0 6px 0;
}

/* CTA box */
.cta-box {
    border-left: 3px solid #1877F2;
    padding: 10px 16px;
    background: rgba(24, 119, 242, 0.04);
    border-radius: 0 8px 8px 0;
    font-weight: 500;
    font-size: 0.92rem;
    margin: 8px 0;
    color: inherit;
}

/* Image guidance caption */
.img-guidance {
    font-size: 0.8rem;
    color: #999;
    font-style: italic;
    margin-top: 4px;
}

/* Section label */
.section-label {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 600;
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #888;
    margin-bottom: 4px;
}

/* Card header */
.card-header {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    font-size: 1.15rem;
    letter-spacing: -0.01em;
}

/* Post timestamp */
.post-meta {
    font-size: 0.75rem;
    color: #999;
    text-align: right;
}

/* Topic tag */
.topic-tag {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 6px;
    background: #f0f2f5;
    font-size: 0.78rem;
    font-weight: 500;
    color: #555;
    margin-top: 2px;
}

/* Image grid in post card */
.fb-image-grid {
    display: grid;
    gap: 4px;
    border-radius: 8px;
    overflow: hidden;
    margin: 6px 0;
    max-width: 520px;
}
.fb-image-grid img {
    width: 100%;
    height: 100%;
    object-fit: cover;
}
.fb-image-grid.grid-1 { grid-template-columns: 1fr; max-height: 380px; }
.fb-image-grid.grid-2 { grid-template-columns: 1fr 1fr; max-height: 300px; }
.fb-image-grid.grid-3 { grid-template-columns: 1fr 1fr; max-height: 360px; }
.fb-image-grid.grid-3 > :first-child { grid-row: 1 / 3; }
.fb-image-grid.grid-many { grid-template-columns: 1fr 1fr 1fr; max-height: 260px; }

/* Upload gallery */
.upload-count {
    font-size: 0.85rem;
    font-weight: 500;
    color: #666;
    margin-bottom: 6px;
}
</style>
""", unsafe_allow_html=True)


def read_json_file(path, fallback):
    if not path.exists():
        return fallback

    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return fallback


def write_json_file(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def prepare_image_for_vision(image_bytes):
    with Image.open(io.BytesIO(image_bytes)) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((VISION_MAX_IMAGE_SIDE, VISION_MAX_IMAGE_SIDE))

        output = io.BytesIO()
        image.save(output, format="JPEG", quality=VISION_JPEG_QUALITY, optimize=True)
        return output.getvalue()


def load_saved_posts():
    return read_json_file(SAVED_POSTS_FILE, [])


def save_saved_posts(posts):
    write_json_file(SAVED_POSTS_FILE, posts)


def make_id(prefix):
    raw = f"{prefix}-{datetime.now().isoformat()}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:12]


def remove_vietnamese_accents(text):
    text = text.replace("Đ", "D").replace("đ", "d")
    normalized_text = unicodedata.normalize("NFD", text)
    return "".join(char for char in normalized_text if unicodedata.category(char) != "Mn")


def clean_hashtag_value(value):
    value = remove_vietnamese_accents(str(value))
    value = re.sub(r"[^A-Za-z0-9]", "", value)
    return f"#{value}" if value else ""


def normalize_hashtags(value):
    if isinstance(value, list):
        raw_items = value
    else:
        raw_items = re.findall(r"#?[^\s,#]+", str(value))

    hashtags = []
    for item in raw_items:
        cleaned = clean_hashtag_value(str(item).lstrip("#"))
        if cleaned and cleaned not in hashtags:
            hashtags.append(cleaned)

    return hashtags[:6]


def hashtag_from_phrase(phrase):
    words = re.findall(r"[A-Za-z0-9]+", remove_vietnamese_accents(str(phrase)).title())
    return f"#{''.join(words)}" if words else ""


def fallback_hashtags(product, audience=""):
    base = [
        hashtag_from_phrase(product),
        hashtag_from_phrase(f"{product} dep"),
        hashtag_from_phrase(f"{product} de phoi"),
        hashtag_from_phrase(audience) if audience else "",
        hashtag_from_phrase("goi y phoi do"),
    ]

    hashtags = []
    for item in base:
        cleaned = clean_hashtag_value(item.lstrip("#"))
        if cleaned and cleaned not in hashtags:
            hashtags.append(cleaned)

    return hashtags[:4]


def hashtag_quality_instruction():
    return """
- Hashtag chỉ đặt cuối bài, không nhồi trong từng đoạn.
- Mỗi bài dùng 3-5 hashtag, ưu tiên hashtag sát sản phẩm, nhu cầu, dịp dùng hoặc nhóm khách hàng.
- Không dùng hashtag mẫu cứng như #NuocHoaMini #MuiHuongMoiNgay nếu không thật sự khớp.
- Không dùng hashtag placeholder như #HashtagSatSanPham #NhuCauKhachHang #GoiYHomNay.
- Không dùng hashtag tiếng Anh chung chung như #TrendyStyle nếu người dùng không yêu cầu.
- Không dùng hashtag vô nghĩa, sai chính tả, quá dài, hoặc nghe như máy dịch.
- Hashtag phải không dấu, chỉ dùng chữ Latin và số.
""".strip()


def caption_style_instruction():
    return """
- Viết như người thật đang chia sẻ trên Facebook/Instagram, không phải copywriter hay máy viết.
- Câu mở đầu phải gây tò mò hoặc chạm cảm xúc: hỏi ngược, kể tình huống, nói thẳng nỗi đau khách hàng.
- Giọng văn phải có hơi thở cá nhân: dùng "mình", "bạn", "nè", "nha" — tự nhiên như nhắn tin cho bạn bè.
- Xen kẽ câu ngắn và câu dài để tạo nhịp đọc. Viết 3-5 đoạn ngắn, cách nhau bằng dòng trống.
- Tránh liệt kê kiểu bullet point. Tránh giọng quảng cáo cứng nhắc kiểu "Sản phẩm cao cấp, chất lượng vượt trội".
- Thay vì nói tính năng, hãy vẽ ra cảnh dùng: "Sáng thứ hai, xịt nhẹ một lớp trước khi ra cửa — cả ngày tự tin mà không cần spray lại."
- CTA phải nhẹ nhàng, mời gọi chứ không ép: "Inbox mình tư vấn nha" thay vì "MUA NGAY HÔM NAY!".
- KHÔNG dùng các cụm từ sáo rỗng: "chất lượng cao", "giá cả phải chăng", "sản phẩm tuyệt vời", "không thể bỏ lỡ".
- KHÔNG dùng giọng văn AI: tránh câu quá trau chuốt, quá đều tay, quá hoàn hảo — nên có chút bất hoàn hảo tự nhiên.
- Có thể dùng 3-6 emoji phù hợp ngữ cảnh như ✨ 📌 💌 🛍️ 👗 👕, không chỉ lặp mỗi 😊.
- Không dùng markdown blockquote, không đặt ký tự ">" ở đầu dòng.
- Không tự nhận "chính hãng", "auth", "hàng hiệu", "feedback thật" nếu dữ liệu đầu vào không nói rõ.
- Không bịa tình huống kiểu "mình vừa nhận được tin nhắn từ bạn bè" nếu không có dữ liệu thật.
- Không viết như đang phân tích ảnh: tránh "Ảnh 1 cho thấy", "ảnh này", "từ ảnh này", "nhìn vào ảnh".
""".strip()


def caption_reasoning_instruction():
    return """
Trước khi viết caption, hãy tự suy luận như chủ shop thật, nhưng KHÔNG trình bày từng bước suy luận trong caption.

Mỗi bài phải tự chọn một góc viết riêng dựa trên dữ liệu:
- Khách đang có nhu cầu hoặc băn khoăn gì?
- Search công khai gợi ra CTA/ngôn ngữ bán hàng nào?
- Ảnh upload có chi tiết nào đáng khai thác: màu, form, chất liệu, vibe, hoàn cảnh dùng?
- Bài này nên bán bằng cảm xúc, mẹo chọn đồ, tình huống đời thường, niềm tin, hay lời mời inbox?

Quy tắc chống fit cứng:
- Không dùng cùng một góc viết cho nhiều bài trong cùng lần tạo.
- Không lặp công thức mở bài giống nhau.
- Không ép mọi bài theo kiểu: hook -> lợi ích -> CTA.
- Không dùng caption mẫu có thể thay tên sản phẩm là dùng được.
- Caption phải có một chi tiết cụ thể khiến người đọc thấy bài này được viết riêng cho ảnh/sản phẩm này.

Trong JSON, điền ngắn gọn các trường kiểm tra suy luận:
- angle: góc viết đã chọn.
- customer_insight: nhu cầu/băn khoăn khách hàng.
- search_insight_used: insight lấy từ research.
- image_detail_used: chi tiết ảnh được dùng.
""".strip()


def clean_hashtags_in_text(text):
    def normalize_match(match):
        cleaned = clean_hashtag_value(match.group(1))
        return cleaned

    return re.sub(r"#([^\s,#]+)", normalize_match, text)


def remove_hashtags_from_caption(text):
    text = re.sub(r"(?m)^\s*(#\S+\s*)+$", "", str(text))
    text = re.sub(r"\s*(#\S+)(?=\s|$)", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def contains_cjk(text):
    return bool(re.search(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af]", str(text)))


def strip_non_vietnamese_language_noise(text):
    cleaned_lines = []
    for line in str(text).splitlines():
        sentence_parts = re.split(r"(?<=[.!?。！？])\s+", line)
        kept_parts = []

        for sentence in sentence_parts:
            if contains_cjk(sentence):
                continue
            kept_parts.append(sentence)

        cleaned_lines.append(" ".join(kept_parts))

    text = "\n".join(cleaned_lines)
    text = re.sub(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af]+", "", text)
    text = re.sub(r"[。！？]", "", text)
    text = re.sub(r"\s{2,}", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return text.strip()


def strip_markdown_artifacts(text):
    text = str(text)
    text = re.sub(r"^\s*```(?:json|markdown|text)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```\s*$", "", text)
    cleaned_lines = []
    for line in text.splitlines():
        line = re.sub(r"^\s*>\s?", "", line)
        line = re.sub(r"^\s*[-*]\s+(?=\S)", "", line)
        cleaned_lines.append(line.rstrip())
    return "\n".join(cleaned_lines).strip()


def clean_model_text(text):
    text = strip_non_vietnamese_language_noise(text)
    text = strip_markdown_artifacts(text)
    text = text.replace("[", "").replace("]", "")
    text = clean_hashtags_in_text(text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def remove_image_analysis_voice(text):
    text = str(text)
    text = re.sub(r"\bẢnh\s*\d+\s*(cho thấy|thể hiện|có|là)\s*", "", text, flags=re.I)
    text = re.sub(r"\bHình\s*\d+\s*(cho thấy|thể hiện|có|là)\s*", "", text, flags=re.I)
    text = re.sub(r"\bTrong ảnh\s*(này)?[,:\s]*", "", text, flags=re.I)
    text = re.sub(r"\bNhìn vào\s*(ảnh|hình|kệ quần áo)[^,.!?]*[,:\s]*", "", text, flags=re.I)
    text = re.sub(r"\btừ ảnh này\b", "từ outfit này", text, flags=re.I)
    text = re.sub(r"\btừ hình này\b", "từ outfit này", text, flags=re.I)
    text = re.sub(r"\bảnh này\b", "mẫu này", text, flags=re.I)
    text = re.sub(r"\bhình này\b", "mẫu này", text, flags=re.I)
    text = re.sub(r"\bcác sản phẩm (shop mình|chúng tôi) cung cấp\b", "những mẫu đang có ở shop", text, flags=re.I)
    text = re.sub(r"\bsản phẩm (shop mình|chúng tôi) cung cấp\b", "mẫu đang có ở shop", text, flags=re.I)
    return text.strip()


def remove_caption_meta_voice(text):
    text = str(text)
    text = re.sub(
        r"Mình muốn chia sẻ về những gợi ý[^:.!?]*(mà mình vừa tìm được từ outfit này)?[:\s]*",
        "",
        text,
        flags=re.I,
    )
    text = re.sub(r"\bmà mình vừa tìm được từ outfit này\b", "", text, flags=re.I)
    text = re.sub(
        r"Hãy cùng khám phá cách (shop mình|chúng tôi) giúp bạn tìm ra outfit phù hợp với mọi hoàn cảnh trong ngày!?",
        "Bạn chọn đi làm, đi chơi hay cà phê nhẹ nhàng đều có thể phối theo vibe riêng.",
        text,
        flags=re.I,
    )
    text = re.sub(
        r"Mình đang cần một gợi ý về cách phối đồ cho ([^?]+)\?",
        r"Cần gợi ý phối đồ cho \1?",
        text,
        flags=re.I,
    )
    text = re.sub(
        r"bạn có thể cảm nhận được sự đa dạng của [^.!?]+[.!?]",
        "kệ đồ nhiều màu giúp bạn dễ chọn đúng mood hôm nay.",
        text,
        flags=re.I,
    )
    text = re.sub(
        r"kệ quần áo đầy đủ màu sắc và kiểu dáng",
        "Kệ đồ nhiều màu, nhiều kiểu dáng nên bạn dễ chọn theo mood hôm nay",
        text,
        flags=re.I,
    )
    text = re.sub(r"\bbuổi chiều làm việc\b", "buổi chiều đi làm", text, flags=re.I)
    text = re.sub(
        r"(Kệ đồ nhiều màu[^.!?]*[.!?]?)\s*kệ đồ nhiều màu[^.!?]*[.!?]?",
        r"\1",
        text,
        flags=re.I,
    )
    return text.strip()


def format_caption_for_facebook(text):
    text = re.sub(r"[ \t]+", " ", str(text)).strip()
    if "\n\n" in text:
        return re.sub(r"\n{3,}", "\n\n", text)

    sentences = re.split(r"(?<=[.!?])\s+", text)
    paragraphs = []
    current = []
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        current.append(sentence)
        if len(current) >= 2 or len(" ".join(current)) > 135:
            paragraphs.append(" ".join(current))
            current = []

    if current:
        paragraphs.append(" ".join(current))

    return "\n\n".join(paragraphs).strip()


def add_facebook_attention_note(text):
    text = str(text).strip()
    plain = remove_vietnamese_accents(text).lower()
    fashion_terms = {"quan ao", "ao", "vay", "dam", "outfit", "thoi trang", "phoi do", "form", "size"}
    has_fashion = any(term in plain for term in fashion_terms)
    has_note = any(note in plain for note in {"goi y nho", "luu y", "note nho", "meo nho"})
    if not has_fashion or has_note:
        return text

    note = "✨ Gợi ý nhỏ: chọn màu hoặc form theo dáng người và hoàn cảnh mặc, tổng thể sẽ gọn hơn nhiều."
    paragraphs = [paragraph.strip() for paragraph in text.split("\n\n") if paragraph.strip()]
    cta_words = {"inbox", "comment", "nhắn", "nhan", "ib", "tư vấn", "tu van"}
    cta_index = -1
    for index in range(len(paragraphs) - 1, -1, -1):
        normalized_paragraph = remove_vietnamese_accents(paragraphs[index]).lower()
        if any(remove_vietnamese_accents(word).lower() in normalized_paragraph for word in cta_words):
            cta_index = index
            break

    if cta_index > 0:
        paragraphs.insert(cta_index, note)
    else:
        paragraphs.append(note)
    return "\n\n".join(paragraphs)


def merge_lonely_emoji_paragraphs(text):
    paragraphs = [paragraph.strip() for paragraph in str(text).split("\n\n") if paragraph.strip()]
    merged = []
    for paragraph in paragraphs:
        if merged and not re.search(r"[A-Za-zÀ-ỹ0-9]", paragraph):
            merged[-1] = f"{merged[-1]} {paragraph}".strip()
        else:
            merged.append(paragraph)
    return "\n\n".join(merged)


def polish_caption_text(text):
    text = clean_model_text(text)
    text = remove_image_analysis_voice(text)
    text = remove_caption_meta_voice(text)
    replacements = {
        "shop chúng tôi": "shop mình",
        "chúng tôi": "shop mình",
        "lựa chọn hoàn hảo": "gợi ý dễ thử",
        "sản phẩm tuyệt vời": "món đồ dễ dùng",
        "chất lượng cao": "dễ mặc, dễ phối",
        "chính hãng": "",
    }
    for old, new in replacements.items():
        text = re.sub(re.escape(old), new, text, flags=re.I)

    text = re.sub(r"\bquần áo và dễ mặc\b", "quần áo dễ mặc", text, flags=re.I)
    text = re.sub(r"\bsản phẩm và dễ mặc\b", "sản phẩm dễ mặc", text, flags=re.I)
    text = re.sub(r"\s+([,.!?])", r"\1", text)
    text = re.sub(r"([.!?]){2,}", r"\1", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = format_caption_for_facebook(text)
    text = add_facebook_attention_note(text)
    text = merge_lonely_emoji_paragraphs(text)
    return text.strip()


def safe_filename(filename):
    stem = Path(filename).stem[:50] or "image"
    suffix = Path(filename).suffix.lower() or ".jpg"
    stem = remove_vietnamese_accents(stem)
    stem = re.sub(r"[^A-Za-z0-9_-]+", "-", stem).strip("-") or "image"
    return f"{stem}{suffix}"


def cache_uploaded_images(uploaded_images):
    records = []
    for index, uploaded_image in enumerate(uploaded_images or [], start=1):
        image_bytes = uploaded_image.getvalue()
        digest = hashlib.sha1(image_bytes).hexdigest()[:12]
        filename = f"{digest}-{safe_filename(uploaded_image.name)}"
        path = UPLOAD_DIR / filename
        if not path.exists():
            path.write_bytes(image_bytes)

        records.append(
            {
                "label": f"Ảnh {index}",
                "name": uploaded_image.name,
                "path": str(path),
                "digest": digest,
            }
        )

    return records


def clean_search_query(query):
    query = str(query).strip()
    query = re.sub(r"\s+", " ", query)
    query = query.replace("“", '"').replace("”", '"')
    return query[:160]


def dedupe_queries(queries):
    cleaned_queries = []
    seen = set()
    for query in queries:
        cleaned = clean_search_query(query)
        key = remove_vietnamese_accents(cleaned).lower()
        if cleaned and key not in seen:
            seen.add(key)
            cleaned_queries.append(cleaned)
    return cleaned_queries


def research_product_phrase(product):
    text = str(product).strip()
    text = re.sub(r"\b(bán|kinh doanh|shop|cửa hàng|online|sỉ|lẻ)\b", " ", text, flags=re.I)
    text = re.sub(r"\s+", " ", text).strip()
    return text or str(product).strip()


def domain_from_url(url):
    try:
        domain = urlparse(url).netloc.lower()
    except Exception:
        return ""
    return domain[4:] if domain.startswith("www.") else domain


def url_text(url):
    try:
        parsed = urlparse(url)
    except Exception:
        return ""
    text = f"{parsed.netloc} {parsed.path}"
    text = re.sub(r"[-_/]+", " ", text)
    return html.unescape(text)


def is_social_url(url):
    domain = domain_from_url(url)
    return any(domain == item or domain.endswith(f".{item}") for item in SOCIAL_DOMAINS)


def base_search_queries(product, brand_name, audience, platforms):
    clean_product = research_product_phrase(product)
    clean_brand = brand_name.strip()
    clean_audience = audience.strip()

    core_queries = [
        f"{clean_product} caption bán hàng",
        f"{clean_product} feedback khách",
        f"{clean_product} review",
        f"{clean_product} outfit",
    ]

    fallback_queries = [
        f"{clean_product} inbox shop",
        f"{clean_product} sẵn hàng",
        f"{clean_product} chốt đơn",
        f"{clean_product} size",
        f"{clean_product} freesize",
        f"{clean_product} inbox",
        f"site:facebook.com {clean_product} inbox",
        f"site:facebook.com {clean_product} sẵn hàng",
        f"site:facebook.com {clean_product} feedback",
        f"site:facebook.com {clean_product} chốt đơn",
        f"site:instagram.com {clean_product} outfit",
        f"site:instagram.com {clean_product} new collection",
        f"site:tiktok.com {clean_product} inbox",
        f'"{clean_product}" "inbox"',
        f'"{clean_product}" "sẵn hàng"',
    ]

    if clean_audience:
        core_queries.extend(
            [
                f'"{clean_product}" "{clean_audience}"',
                f'"{clean_product}" "{clean_audience}" "review"',
            ]
        )

    if clean_brand:
        core_queries.extend(
            [
                f'"{clean_brand}" "{clean_product}"',
                f'"{clean_brand}" "feedback"',
            ]
        )

    queries = core_queries + fallback_queries

    if "Facebook" not in platforms:
        queries = [query for query in queries if "facebook.com" not in query]

    if "Instagram" not in platforms:
        queries = [query for query in queries if "instagram.com" not in query]

    return dedupe_queries(queries)


def fallback_search_queries(product, platforms):
    clean_product = research_product_phrase(product)
    queries = [
        f"{clean_product} inbox shop",
        f"{clean_product} sẵn hàng",
        f"{clean_product} chốt đơn",
        f"{clean_product} size",
        f"{clean_product} outfit",
        f"site:facebook.com {clean_product} inbox",
        f"site:instagram.com {clean_product} outfit",
        f"site:tiktok.com {clean_product} inbox",
    ]
    if "Facebook" not in platforms:
        queries = [query for query in queries if "facebook.com" not in query]
    if "Instagram" not in platforms:
        queries = [query for query in queries if "instagram.com" not in query]
    return dedupe_queries(queries)


def ai_suggest_search_queries(product, brand_name, audience, platforms, max_queries=8):
    prompt = f"""
Bạn là research assistant cho content Facebook/Instagram.

Hãy đề xuất {max_queries} từ khóa tìm kiếm tốt nhất để tìm nội dung công khai liên quan.

Thông tin:
- Sản phẩm/dịch vụ: {product}
- Thương hiệu/shop: {brand_name or "Chưa cung cấp"}
- Khách hàng mục tiêu: {audience}
- Nền tảng cần học: {", ".join(platforms)}

Mục tiêu search:
- Tìm bài đăng bán hàng thật, caption thật, cách dùng CTA thật.
- Tìm từ khóa bán hàng, CTA, review, feedback, ưu đãi.
- Tìm insight hình ảnh/reel nhưng không copy nội dung.

Quy tắc query:
- Ưu tiên tiếng Việt.
- Ưu tiên query có các từ: inbox, sẵn hàng, feedback, size, outfit, chốt đơn.
- Có cả query theo site:facebook.com/site:instagram.com/site:tiktok.com nếu phù hợp.
- Không dùng query quá dài.
- Không tìm nội dung riêng tư.
- Không bịa tên đối thủ cụ thể.
- Tránh query về kinh doanh, bán buôn, nguồn hàng, code website, đồ án, tuyển dụng.

Trả về JSON đúng cấu trúc:
{{"queries": ["query 1", "query 2"]}}
"""
    try:
        raw = call_json_model(TEXT_MODEL, prompt, max_tokens=500)
        data = parse_json_response(raw, {"queries": []})
    except Exception:
        return []

    queries = data.get("queries", []) if isinstance(data, dict) else []
    return dedupe_queries(queries)[:max_queries]


def generate_search_queries(product, brand_name, audience, platforms, use_ai_queries=True, max_queries=10):
    base_queries = base_search_queries(product, brand_name, audience, platforms)
    fallback_queries = fallback_search_queries(product, platforms)
    if not use_ai_queries:
        return dedupe_queries(base_queries)[:max_queries]

    base_limit = min(4, max_queries)
    ai_limit = max(0, max_queries - base_limit)
    ai_queries = ai_suggest_search_queries(
        product,
        brand_name,
        audience,
        platforms,
        max_queries=max(ai_limit, 4),
    )

    mixed_queries = base_queries[:base_limit] + ai_queries + fallback_queries
    return dedupe_queries(mixed_queries)[:max_queries]


def product_keywords(product):
    product_text = remove_vietnamese_accents(research_product_phrase(product)).lower()
    stopwords = {"ban", "kinh", "doanh", "shop", "cua", "hang", "online", "cho", "voi", "all"}
    return [word for word in re.findall(r"[a-z0-9]+", product_text) if len(word) >= 3 and word not in stopwords]


def score_search_result(product, title, body, url):
    haystack = remove_vietnamese_accents(f"{title} {body} {url_text(url)}").lower()
    domain = domain_from_url(url)
    score = 0

    for word in product_keywords(product):
        if word in haystack:
            score += 2

    for term in POSITIVE_STYLE_TERMS:
        normalized_term = remove_vietnamese_accents(term).lower()
        if normalized_term in haystack:
            score += 2

    if is_social_url(url):
        score += 2

    for term in NEGATIVE_RESEARCH_TERMS:
        normalized_term = remove_vietnamese_accents(term).lower()
        if normalized_term in haystack:
            score -= 4

    if any(domain == item or domain.endswith(f".{item}") for item in NEGATIVE_DOMAINS):
        score -= 5

    return score


def result_matches_product(product, title, body, url=""):
    haystack = remove_vietnamese_accents(f"{title} {body} {url_text(url)}").lower()
    keywords = product_keywords(product)
    if not keywords:
        return True

    matched_count = sum(1 for word in keywords if word in haystack)
    has_style_signal = any(remove_vietnamese_accents(term).lower() in haystack for term in POSITIVE_STYLE_TERMS)
    return matched_count >= min(2, len(keywords)) or (matched_count >= 1 and has_style_signal)


def search_google_custom(query, api_key, cx, max_results):
    params = {
        "key": api_key,
        "cx": cx,
        "q": query,
        "num": min(max_results, 10),
        "lr": "lang_vi",
    }
    response = requests.get(GOOGLE_CUSTOM_SEARCH_URL, params=params, timeout=20)
    response.raise_for_status()
    data = response.json()

    results = []
    for item in data.get("items", []):
        results.append(
            {
                "query": query,
                "title": item.get("title", "").strip(),
                "href": item.get("link", "").strip(),
                "body": item.get("snippet", "").strip(),
            }
        )

    return results


def extract_style_sample(text, limit=PAGE_TEXT_LIMIT):
    text = clean_model_text(text)
    lines = []
    for line in text.splitlines():
        line = re.sub(r"\s+", " ", line).strip()
        if not line:
            continue
        normalized = remove_vietnamese_accents(line).lower()
        if any(remove_vietnamese_accents(term).lower() in normalized for term in POSITIVE_STYLE_TERMS):
            lines.append(line)
        elif len(line) >= 45 and len(lines) < 5:
            lines.append(line)

    sample = " ".join(lines) if lines else text
    sample = re.sub(r"\s+", " ", sample).strip()
    return sample[:limit]


def fetch_public_page_text(url):
    if not url or is_social_url(url):
        return ""

    try:
        response = requests.get(url, headers=REQUEST_HEADERS, timeout=8)
        response.raise_for_status()
    except Exception:
        return ""

    content_type = response.headers.get("content-type", "").lower()
    if "text/html" not in content_type:
        return ""

    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form", "noscript"]):
        tag.decompose()

    parts = []
    for selector in [
        "meta[name='description']",
        "meta[property='og:description']",
        "h1",
        "h2",
        "p",
        "li",
    ]:
        for node in soup.select(selector):
            text = node.get("content") if node.name == "meta" else node.get_text(" ", strip=True)
            text = html.unescape(text or "")
            text = re.sub(r"\s+", " ", text).strip()
            if text and len(text) >= 20:
                parts.append(text)

    page_text = "\n".join(dict.fromkeys(parts))
    return extract_style_sample(page_text)


def enrich_search_results_with_page_text(results, product):
    enriched = []
    fetched_count = 0
    for item in results:
        item = dict(item)
        page_text = ""
        if item.get("href") and fetched_count < PAGE_FETCH_LIMIT and not is_social_url(item.get("href", "")):
            page_text = fetch_public_page_text(item["href"])
            if page_text:
                fetched_count += 1

        item["page_text"] = page_text
        item["research_sample"] = page_text or extract_style_sample(f"{item.get('title', '')}. {item.get('body', '')}")
        item["source_type"] = "Đã đọc trang" if page_text else "Snippet search"
        item["score"] = item.get("score", score_search_result(product, item.get("title", ""), item.get("body", ""), item.get("href", "")))
        enriched.append(item)
    return enriched


def search_public_web(
    product,
    queries,
    results_per_query,
    search_provider="DuckDuckGo",
    google_api_key="",
    google_cx="",
):
    results = []
    seen_urls = set()
    raw_results_per_query = min(max(results_per_query * 5, 8), 20)

    if search_provider == "Google Programmable Search API":
        if not google_api_key or not google_cx:
            return [
                {
                    "query": "",
                    "title": "Thiếu cấu hình Google Search",
                    "href": "",
                    "body": "Bạn cần nhập Google API key và Search Engine ID (cx), hoặc chuyển về DuckDuckGo.",
                }
            ]

        for query in queries:
            try:
                found_items = search_google_custom(query, google_api_key, google_cx, raw_results_per_query)
            except Exception as error:
                results.append(
                    {
                        "query": query,
                        "title": "Không lấy được kết quả",
                        "href": "",
                        "body": str(error),
                    }
                )
                continue

            for item in found_items:
                url = item.get("href") or item.get("url") or ""
                if url in seen_urls:
                    continue

                title = item.get("title", "").strip()
                body = item.get("body", "").strip()
                score = score_search_result(product, title, body, url)
                if score < 0 or not result_matches_product(product, title, body, url):
                    continue

                seen_urls.add(url)
                results.append(
                    {
                        "query": query,
                        "title": title,
                        "href": url,
                        "body": body,
                        "score": score,
                    }
                )

        return enrich_search_results_with_page_text(results[:20], product)

    with DDGS() as ddgs:
        for query in queries:
            try:
                found_items = ddgs.text(query, max_results=raw_results_per_query)
            except Exception as error:
                results.append(
                    {
                        "query": query,
                        "title": "Không lấy được kết quả",
                        "href": "",
                        "body": str(error),
                    }
                )
                continue

            for item in found_items:
                url = item.get("href") or item.get("url") or ""
                if url in seen_urls:
                    continue

                title = item.get("title", "").strip()
                body = item.get("body", "").strip()
                score = score_search_result(product, title, body, url)
                if score < 0 or not result_matches_product(product, title, body, url):
                    continue

                seen_urls.add(url)
                results.append(
                    {
                        "query": query,
                        "title": title,
                        "href": url,
                        "body": body,
                        "score": score,
                    }
                )

    return enrich_search_results_with_page_text(results[:20], product)


def extract_research_signals(search_results):
    text = " ".join(
        f"{item.get('title', '')} {item.get('body', '')} {item.get('research_sample', '')}"
        for item in search_results
    ).lower()
    known_signals = [
        "review",
        "feedback",
        "inbox",
        "ib",
        "đặt hàng",
        "sale",
        "ưu đãi",
        "giá tốt",
        "giá rẻ",
        "chính hãng",
        "authentic",
        "combo",
        "quà tặng",
        "dễ mang theo",
        "tiện lợi",
        "thơm lâu",
        "lưu hương",
        "tư vấn",
        "best seller",
        "hàng sẵn",
        "sẵn hàng",
        "size",
        "freesize",
        "outfit",
        "phối đồ",
        "chốt đơn",
    ]

    return [signal for signal in known_signals if signal in text]


def build_research_context(search_results):
    if not search_results:
        return "Không có dữ liệu research công khai."

    signals = extract_research_signals(search_results)
    signal_text = ", ".join(signals) if signals else "chưa có tín hiệu rõ ràng"
    result_notes = []

    for index, item in enumerate(search_results[:8], start=1):
        title = clean_model_text(item.get("title", ""))[:140]
        body = clean_model_text(item.get("research_sample") or item.get("body", ""))[:520]
        query = clean_model_text(item.get("query", ""))[:120]
        source_type = item.get("source_type", "Snippet search")
        score = item.get("score", "")
        score_text = f" · điểm liên quan {score}" if score != "" else ""
        result_notes.append(
            f"{index}. Query: {query}\n"
            f"   Nguồn: {source_type}{score_text}\n"
            f"   Nội dung học được: {title}. {body}"
        )

    result_text = "\n".join(result_notes)

    return f"""
Đã tìm thấy {len(search_results)} kết quả công khai có liên quan.
Tín hiệu nội dung có thể tham khảo: {signal_text}.

Tóm tắt thông tin thu thập được:
{result_text}

Cách dùng dữ liệu search:
- Học kiểu CTA thật: inbox, tư vấn size, sẵn hàng, hỏi mẫu/size/màu.
- Học nhu cầu khách: phối đồ, đi làm, đi chơi, mặc hằng ngày, chọn size, tìm outfit.
- Học nhịp viết bán hàng: ngắn, gần gũi, có câu hỏi kéo bình luận/inbox.
- Không copy tên shop, tên tài khoản, link, địa danh, hashtag hoặc câu chữ từ kết quả search.
- Không tự nhận chính hãng/hàng hiệu/feedback nếu dữ liệu không đủ rõ.
""".strip()


def run_public_research(
    product,
    brand_name,
    audience,
    platforms,
    results_per_query,
    search_provider,
    use_ai_queries,
    google_api_key="",
    google_cx="",
    expanded=True,
):
    with st.spinner("Đang tạo từ khóa tìm kiếm..."):
        search_queries = generate_search_queries(
            product,
            brand_name,
            audience,
            platforms,
            use_ai_queries=use_ai_queries,
        )

    with st.expander("Từ khóa AI dùng để search", expanded=expanded):
        for query in search_queries:
            st.write(f"- {query}")

    with st.spinner("Đang tìm nội dung công khai trên web..."):
        search_results = search_public_web(
            product,
            search_queries,
            results_per_query,
            search_provider=search_provider,
            google_api_key=google_api_key,
            google_cx=google_cx,
        )

    with st.expander("Kết quả công khai tìm được", expanded=expanded):
        if not search_results:
            st.info("Chưa tìm thấy kết quả phù hợp.")

        for result in search_results:
            st.markdown(f"**{result['title'] or 'Không có tiêu đề'}**")
            if result["href"]:
                st.caption(result["href"])
            source_type = result.get("source_type", "Snippet search")
            score = result.get("score", "")
            st.caption(f"{source_type} · điểm liên quan {score}")
            st.write(result.get("research_sample") or result.get("body", ""))
            st.divider()

    return search_results


def analyze_uploaded_images(uploaded_images):
    if not uploaded_images:
        return "Chưa có ảnh người dùng upload."

    image_notes = []
    for index, uploaded_image in enumerate(uploaded_images, start=1):
        image_bytes = uploaded_image.getvalue()
        try:
            image_bytes_for_model = prepare_image_for_vision(image_bytes)
        except Exception:
            image_bytes_for_model = image_bytes

        prompt = """
Bạn là trợ lý phân tích ảnh sản phẩm để viết caption bán hàng.

Hãy mô tả ngắn gọn ảnh này bằng tiếng Việt:
- Ảnh có sản phẩm gì?
- Màu sắc/bố cục/cảm giác hình ảnh ra sao?
- Điểm nào có thể dùng để viết caption?
- Ảnh phù hợp kiểu bài nào trên Facebook/Instagram?

Không bịa thương hiệu, giá, feedback hoặc công dụng nếu ảnh không thể hiện rõ.
Trả lời tối đa 6 dòng.
"""

        last_error = None
        for context_tokens in (VISION_CONTEXT_TOKENS, VISION_RETRY_CONTEXT_TOKENS):
            try:
                response = ollama.chat(
                    model=VISION_MODEL,
                    messages=[
                        {
                            "role": "user",
                            "content": prompt,
                            "images": [image_bytes_for_model],
                        }
                    ],
                    options={"temperature": 0.4, "num_ctx": context_tokens, "num_predict": 220},
                )
                image_content = remove_image_analysis_voice(clean_model_text(response["message"]["content"]))
                image_notes.append(
                    f"Chi tiết sản phẩm/góc chụp từ file {uploaded_image.name} "
                    "(chỉ dùng làm ý, không nhắc tên file hoặc số thứ tự trong caption):\n"
                    f"{image_content}"
                )
                break
            except Exception as error:
                last_error = error
                if "exceeds the available context size" in str(error) and context_tokens != VISION_RETRY_CONTEXT_TOKENS:
                    continue

                error_text = str(last_error)
                if "exceeds the available context size" in error_text:
                    image_notes.append(
                        f"Ảnh {index} ({uploaded_image.name}): Chưa phân tích được ảnh vì ảnh quá lớn so với ngữ cảnh model. "
                        "Hãy thử ảnh nhỏ hơn hoặc tăng VISION_RETRY_CONTEXT_TOKENS trong app.py."
                    )
                else:
                    image_notes.append(f"Ảnh {index} ({uploaded_image.name}): Chưa phân tích được ảnh. Lỗi: {last_error}")
                break

    return "\n\n".join(image_notes)


def call_json_model(model, prompt, max_tokens=1200, context_tokens=4096):
    response = ollama.chat(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "Bạn là trợ lý viết nội dung mạng xã hội bằng tiếng Việt. "
                    "Chỉ dùng tiếng Việt tự nhiên, có thể dùng emoji phổ biến. "
	                    "Tuyệt đối không dùng tiếng Trung, tiếng Nhật, tiếng Hàn hoặc tiếng Anh dài trong caption, kể cả khi dữ liệu đầu vào có ngôn ngữ đó. "
	                    "Nếu gặp thông tin nước ngoài, hãy diễn đạt lại hoàn toàn bằng tiếng Việt. "
	                    "Không dùng markdown blockquote hoặc ký tự > ở đầu dòng. "
	                    "Chỉ trả về JSON hợp lệ, không dùng markdown."
	                ),
            },
            {"role": "user", "content": prompt},
        ],
        format="json",
        options={"temperature": 0.55, "num_ctx": context_tokens, "num_predict": max_tokens},
    )
    return response["message"]["content"]


def parse_json_response(text, fallback):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", text)
        if not match:
            return fallback

    try:
        return json.loads(match.group(1))
    except json.JSONDecodeError:
        return fallback


def plan_slot_for_index(index):
    slots = [
        "Thứ 2 - Khởi động tuần",
        "Thứ 3 - Gợi nhu cầu",
        "Thứ 4 - Tạo niềm tin",
        "Thứ 5 - Chia sẻ giá trị",
        "Thứ 6 - Tăng tương tác",
        "Thứ 7 - Chốt đơn mềm",
        "Chủ nhật - Tổng kết tuần",
    ]
    return slots[(index - 1) % len(slots)]


def default_plan_metadata(index):
    pillars = ["Nhận biết", "Nhu cầu", "Niềm tin", "Giá trị", "Tương tác", "Chuyển đổi", "Duy trì"]
    objectives = [
        "Giúp khách nhớ tới sản phẩm",
        "Khơi gợi vấn đề hoặc mong muốn",
        "Tăng độ tin cậy trước khi mua",
        "Đưa mẹo hữu ích để khách lưu bài",
        "Kéo bình luận và inbox tư vấn",
        "Thúc đẩy khách hỏi mua",
        "Nhắc lại ưu đãi hoặc lý do quay lại",
    ]
    formats = [
        "Ảnh sản phẩm",
        "Ảnh lifestyle",
        "Feedback thật",
        "Mẹo ngắn",
        "Câu hỏi tương tác",
        "Bài bán hàng",
        "Tổng hợp tuần",
    ]
    kpis = ["Reach", "Lượt lưu", "Inbox", "Bình luận", "Tương tác", "Đơn hỏi mua", "Khách quay lại"]
    idx = (index - 1) % 7
    return {
        "slot": plan_slot_for_index(index),
        "content_pillar": pillars[idx],
        "objective": objectives[idx],
        "format": formats[idx],
        "kpi": kpis[idx],
    }


def enrich_plan_posts(posts):
    enriched = []
    for index, post in enumerate(posts, start=1):
        item = dict(post)
        metadata = default_plan_metadata(index)
        for key, value in metadata.items():
            if not item.get(key):
                item[key] = value
        if not item.get("day") or re.match(r"^\s*ngày\s*\d+\s*$", str(item.get("day", "")), flags=re.I):
            item["day"] = item["slot"]
        enriched.append(item)
    return enriched


def default_caption_reasoning(product, index):
    clean_product = research_product_phrase(product) or "sản phẩm"
    options = [
        {
            "angle": "Gợi nhu cầu đời thường",
            "customer_insight": "Khách muốn món dễ dùng, không phải nghĩ quá lâu khi phối.",
            "search_insight_used": "Ưu tiên CTA inbox tư vấn mẫu, size, màu.",
            "image_detail_used": f"Khai thác màu/form/vibe nhìn thấy từ ảnh {clean_product}.",
        },
        {
            "angle": "Tư vấn chọn mẫu",
            "customer_insight": "Khách hay phân vân mẫu nào hợp dáng, hợp hoàn cảnh mặc.",
            "search_insight_used": "Dùng ngôn ngữ tư vấn mềm: hỏi nhu cầu rồi gợi ý tiếp.",
            "image_detail_used": f"Khai thác chi tiết sản phẩm nổi bật trong ảnh {clean_product}.",
        },
        {
            "angle": "Tình huống sử dụng",
            "customer_insight": "Khách muốn hình dung món này dùng trong đời sống thật.",
            "search_insight_used": "Gắn sản phẩm với đi làm, đi chơi, gặp bạn bè, mặc hằng ngày.",
            "image_detail_used": f"Khai thác cảm giác/bối cảnh từ ảnh {clean_product}.",
        },
        {
            "angle": "Tăng tương tác",
            "customer_insight": "Khách dễ phản hồi hơn khi được hỏi gu hoặc nhu cầu cụ thể.",
            "search_insight_used": "Dùng câu hỏi kéo comment/inbox thay vì bán trực diện.",
            "image_detail_used": f"Khai thác lựa chọn màu/kiểu dáng từ ảnh {clean_product}.",
        },
        {
            "angle": "Chốt đơn mềm",
            "customer_insight": "Khách cần lý do đủ rõ để nhắn hỏi nhưng không thích bị ép mua.",
            "search_insight_used": "CTA nhẹ: inbox để tư vấn size, màu, mẫu còn sẵn.",
            "image_detail_used": f"Khai thác điểm dễ mặc/dễ phối của ảnh {clean_product}.",
        },
    ]
    return options[(index - 1) % len(options)]


def normalize_post(item, fallback_day=""):
    hashtags = normalize_hashtags(item.get("hashtags", []))
    caption = remove_hashtags_from_caption(polish_caption_text(item.get("caption", "")))
    return {
        "id": item.get("id") or make_id("post"),
        "day": clean_model_text(item.get("day") or fallback_day),
        "slot": clean_model_text(item.get("slot", "")),
        "content_pillar": clean_model_text(item.get("content_pillar", "")),
        "objective": clean_model_text(item.get("objective", "")),
        "format": clean_model_text(item.get("format", "")),
        "kpi": clean_model_text(item.get("kpi", "")),
        "angle": clean_model_text(item.get("angle", "")),
        "customer_insight": clean_model_text(item.get("customer_insight", "")),
        "search_insight_used": clean_model_text(item.get("search_insight_used", "")),
        "image_detail_used": clean_model_text(item.get("image_detail_used", "")),
        "platforms": item.get("platforms") or ["Facebook", "Instagram"],
        "topic": clean_model_text(item.get("topic", "")),
        "caption": caption,
        "hashtags": hashtags,
        "cta": clean_model_text(item.get("cta", "")),
        "image_guidance": clean_model_text(item.get("image_guidance", "")),
        "status": item.get("status", "draft"),
        "created_at": item.get("created_at", datetime.now().isoformat(timespec="seconds")),
        "image_files": item.get("image_files", []),
        "source": item.get("source", "AI"),
    }


def polish_post_hashtags(post, product, audience=""):
    generic_hashtags = {
        "#NuocHoaMini",
        "#MuiHuongMoiNgay",
        "#SanPham",
        "#HangMoi",
        "#Sale",
        "#HashtagSatSanPham",
        "#NhuCauKhachHang",
        "#GoiYHomNay",
        "#TenSanPhamKhongDau",
        "#NhuCauCuThe",
        "#DoiTuongKhachHang",
        "#AoLenNu",
        "#PhoiDoHangNgay",
        "#ThoiTrangNu",
        "#TrendyStyle",
        "#Hashtag1",
        "#Hashtag2",
        "#TenSanPhamThat",
        "#NhuCauThat",
        "#KhachHangThat",
    }
    hashtags = post.get("hashtags", [])
    has_generic_pair = "#NuocHoaMini" in hashtags and "#MuiHuongMoiNgay" in hashtags
    generic_words = [tag.lstrip("#").lower() for tag in generic_hashtags]
    has_placeholder = any(
        tag in generic_hashtags
        or any(generic_word in tag.lower() for generic_word in generic_words)
        for tag in hashtags
    )

    if not hashtags or has_generic_pair or has_placeholder or all(tag in generic_hashtags for tag in hashtags):
        post["hashtags"] = fallback_hashtags(product, audience)

    return post


def fallback_caption(product, audience, day_number, topic):
    clean_product = product.strip() or "sản phẩm này"
    clean_audience = audience.strip() or "bạn"
    angles = [
        (
            "Gợi nhu cầu",
            f"Có những ngày {clean_audience} chỉ cần một set đồ gọn, dễ mặc, nhìn vào là thấy tự tin hơn một chút ✨",
            f"Với {clean_product}, mình sẽ đi theo cảm giác đời thường: mặc được nhiều dịp, phối không quá khó, lên hình vẫn có điểm nhấn.",
        ),
        (
            "Tư vấn chọn đồ",
            f"Nếu đang phân vân chọn gì cho hôm nay, thử bắt đầu từ màu sắc và form dáng trước nha.",
            f"{clean_product.title()} nên được kể bằng cách gần như một lời tư vấn: hợp đi đâu, phối sao cho gọn, chọn kiểu nào để không bị rối.",
        ),
        (
            "Tình huống sử dụng",
            f"Đi làm, đi chơi hay cà phê nhẹ cuối tuần, đôi khi chỉ cần một món dễ phối là cả outfit sáng lên rồi.",
            f"Điểm chính là để khách thấy món này nằm trong lịch sinh hoạt thật của họ, không phải một bài bán hàng quá cứng.",
        ),
        (
            "Tăng tương tác",
            f"Bạn thường chọn outfit theo màu yêu thích hay theo mood trong ngày?",
            f"Bài này nên mở cuộc trò chuyện trước, hỏi khách thích phong cách nào rồi mời inbox để shop gợi ý tiếp.",
        ),
        (
            "Chốt đơn mềm",
            f"Nếu thấy mẫu hợp gu thì nhắn shop sớm nha, mình tư vấn size/màu cho dễ chọn hơn 💌",
            f"Không cần thúc ép quá mạnh; chỉ cần nói rõ shop có thể tư vấn nhanh, giúp khách bớt ngại hỏi.",
        ),
    ]
    _, hook, body = angles[(day_number - 1) % len(angles)]
    return f"{hook}\n\n{body}\n\nCần mình gợi ý mẫu hợp dáng hoặc hoàn cảnh mặc thì inbox shop mình nha 💌"


def normalize_posts(raw_data, product="", audience="", expected_count=None):
    if isinstance(raw_data, dict):
        items = raw_data.get("posts") or raw_data.get("captions") or []
    elif isinstance(raw_data, list):
        items = raw_data
    else:
        items = []

    normalized = []
    for index, item in enumerate(items, start=1):
        if isinstance(item, str):
            item = {"caption": item}
        fallback_day = plan_slot_for_index(index) if expected_count == 7 else f"Bài {index}"
        post = normalize_post(item, fallback_day=fallback_day)
        reasoning = default_caption_reasoning(product, index)
        for key, value in reasoning.items():
            if not post.get(key):
                post[key] = value
        if expected_count == 7:
            metadata = default_plan_metadata(index)
            for key, value in metadata.items():
                if not post.get(key):
                    post[key] = value
            if not post.get("day") or re.match(r"^\s*ngày\s*\d+\s*$", str(post.get("day", "")), flags=re.I):
                post["day"] = post["slot"]
        if not post["caption"] or len(post["caption"]) < 40:
            post["caption"] = polish_caption_text(fallback_caption(product, audience, index, post.get("topic", "")))
            post["source"] = "fallback"
        normalized.append(polish_post_hashtags(post, product, audience))

    if expected_count:
        while len(normalized) < expected_count:
            day_number = len(normalized) + 1
            metadata = default_plan_metadata(day_number) if expected_count == 7 else {}
            day_label = metadata.get("slot", f"Bài {day_number}")
            topic = f"Gợi ý thứ {day_number}"
            normalized.append(
                {
                    "id": make_id("post"),
                    "day": day_label,
                    "slot": metadata.get("slot", ""),
                    "content_pillar": metadata.get("content_pillar", ""),
                    "objective": metadata.get("objective", ""),
                    "format": metadata.get("format", ""),
                    "kpi": metadata.get("kpi", ""),
                    **default_caption_reasoning(product, day_number),
                    "platforms": ["Facebook", "Instagram"],
                    "topic": topic,
                    "caption": polish_caption_text(fallback_caption(product, audience, day_number, topic)),
                    "hashtags": fallback_hashtags(product, audience),
                    "cta": "Inbox shop mình để được tư vấn nha.",
                    "image_guidance": "Dùng ảnh sản phẩm rõ nhất trong bộ ảnh đã upload.",
                    "status": "draft",
                    "created_at": datetime.now().isoformat(timespec="seconds"),
                    "image_files": [],
                    "source": "fallback",
                }
            )

        normalized = normalized[:expected_count]

    if expected_count == 7:
        normalized = enrich_plan_posts(normalized)

    return normalized


def image_context_from_records(image_records):
    if not image_records:
        return "Chưa có ảnh lưu từ máy."

    return "\n".join(f"- {item['label']}: {item['name']} ({item['path']})" for item in image_records)


def match_images_for_post(post, image_records):
    """Return all uploaded images for every post."""
    return list(image_records) if image_records else []


def attach_image_files(post, image_records):
    post = dict(post)
    post["image_files"] = [item["path"] for item in image_records]
    return post


def approve_post(post, image_records):
    posts = load_saved_posts()
    approved = attach_image_files(post, image_records)
    approved["id"] = make_id("approved")
    approved["status"] = "approved"
    approved["created_at"] = datetime.now().isoformat(timespec="seconds")
    posts.append(approved)
    save_saved_posts(posts)
    return approved


def count_by(posts, key):
    counts = {}
    for post in posts:
        value = post.get(key) or "Chưa rõ"
        counts[value] = counts.get(value, 0) + 1
    return counts


def format_counts(counts):
    return ", ".join(f"{name}: {count}" for name, count in counts.items()) if counts else "Chưa có dữ liệu"


def plan_overview_rows(posts):
    return [
        {
            "Slot": post.get("slot") or post.get("day", ""),
            "Trụ cột": post.get("content_pillar", ""),
            "Mục tiêu": post.get("objective", ""),
            "Định dạng": post.get("format", ""),
            "KPI": post.get("kpi", ""),
            "Chủ đề": post.get("topic", ""),
        }
        for post in posts
    ]


def display_plan_overview(posts):
    rows = plan_overview_rows(posts)
    if not rows:
        return

    st.markdown("**Bảng kế hoạch nội dung**")
    st.caption(
        "Phân bổ: "
        f"trụ cột ({format_counts(count_by(posts, 'content_pillar'))}); "
        f"định dạng ({format_counts(count_by(posts, 'format'))}); "
        f"KPI ({format_counts(count_by(posts, 'kpi'))})."
    )
    st.dataframe(rows, use_container_width=True, hide_index=True)


def posts_to_csv_bytes(posts):
    buffer = io.StringIO()
    writer = csv.DictWriter(
        buffer,
        fieldnames=[
            "day",
            "slot",
            "content_pillar",
            "objective",
            "format",
            "kpi",
            "angle",
            "customer_insight",
            "search_insight_used",
            "image_detail_used",
            "platforms",
            "topic",
            "caption",
            "hashtags",
            "cta",
            "image_guidance",
            "image_files",
            "status",
            "created_at",
        ],
    )
    writer.writeheader()
    for post in posts:
        writer.writerow(
            {
                "day": post.get("day", ""),
                "slot": post.get("slot", ""),
                "content_pillar": post.get("content_pillar", ""),
                "objective": post.get("objective", ""),
                "format": post.get("format", ""),
                "kpi": post.get("kpi", ""),
                "angle": post.get("angle", ""),
                "customer_insight": post.get("customer_insight", ""),
                "search_insight_used": post.get("search_insight_used", ""),
                "image_detail_used": post.get("image_detail_used", ""),
                "platforms": ", ".join(post.get("platforms", [])),
                "topic": post.get("topic", ""),
                "caption": post.get("caption", ""),
                "hashtags": " ".join(post.get("hashtags", [])),
                "cta": post.get("cta", ""),
                "image_guidance": post.get("image_guidance", ""),
                "image_files": ", ".join(post.get("image_files", [])),
                "status": post.get("status", ""),
                "created_at": post.get("created_at", ""),
            }
        )
    return buffer.getvalue().encode("utf-8-sig")


def posts_to_markdown(posts):
    lines = ["# Lịch nội dung đã duyệt", ""]
    for post in posts:
        lines.extend(
            [
                f"## {post.get('day', '')}: {post.get('topic', '')}",
                f"- Slot: {post.get('slot', '')}",
                f"- Trụ cột: {post.get('content_pillar', '')}",
                f"- Mục tiêu: {post.get('objective', '')}",
                f"- Định dạng: {post.get('format', '')}",
                f"- KPI: {post.get('kpi', '')}",
                f"- Góc viết: {post.get('angle', '')}",
                f"- Insight khách: {post.get('customer_insight', '')}",
                f"- Insight search dùng: {post.get('search_insight_used', '')}",
                f"- Chi tiết ảnh dùng: {post.get('image_detail_used', '')}",
                f"- Nền tảng: {', '.join(post.get('platforms', []))}",
                f"- Caption: {post.get('caption', '')}",
                f"- Hashtag: {' '.join(post.get('hashtags', []))}",
                f"- CTA: {post.get('cta', '')}",
                f"- Ảnh dùng: {post.get('image_guidance', '')}",
                "",
            ]
        )
    return "\n".join(lines).encode("utf-8")


def _resolve_display_images(post, image_records):
    """Resolve images to display for a post — from matched records or saved paths."""
    matched = match_images_for_post(post, image_records or [])
    paths = []
    for record in matched:
        if Path(record["path"]).exists():
            paths.append(record)
    if not paths and post.get("image_files"):
        for img_path in post["image_files"]:
            p = Path(img_path)
            if p.exists():
                paths.append({"path": str(p), "label": p.stem[:20], "name": p.name})
    return paths, matched


def _post_profile_name(post, brand_name_fallback=""):
    """Get display name for the FB-style profile header."""
    return brand_name_fallback or "Shop của bạn"


def display_post_card(post, key_prefix, image_records=None, allow_approve=False, brand_name=""):
    card_id = f"{key_prefix}-{post['id']}"
    edit_key = f"editing-{card_id}"
    if edit_key not in st.session_state:
        st.session_state[edit_key] = False

    display_paths, matched_images = _resolve_display_images(post, image_records)
    platforms = post.get("platforms", [])
    profile_name = _post_profile_name(post, brand_name)
    avatar_letter = profile_name[0].upper() if profile_name else "S"
    avatar_cls = "fb-avatar ig" if "Instagram" in platforms and "Facebook" not in platforms else "fb-avatar"

    # Platform badges HTML
    badges_html = " ".join(
        f"<span class='platform-badge {'badge-fb' if p == 'Facebook' else 'badge-ig'}'>{p}</span>" for p in platforms
    )

    topic = post.get("topic", "")
    day_label = post.get("day", "")

    with st.container(border=True):
        # --- FB-style profile header ---
        st.markdown(f"""
        <div class='fb-profile-header'>
            <div class='{avatar_cls}'>{avatar_letter}</div>
            <div class='fb-profile-info'>
                <div class='fb-profile-name'>{profile_name}</div>
                <div class='fb-profile-meta'>
                    {day_label} {badges_html}
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        if topic:
            st.markdown(f"<span class='topic-tag'>{topic}</span>", unsafe_allow_html=True)

        # --- Editing mode ---
        if st.session_state[edit_key]:
            new_caption = st.text_area(
                "Caption", post.get("caption", ""),
                key=f"edit-caption-{card_id}", height=200
            )
            new_hashtags = st.text_input(
                "Hashtag", " ".join(post.get("hashtags", [])),
                key=f"edit-hashtags-{card_id}"
            )
            new_cta = st.text_input(
                "CTA", post.get("cta", ""),
                key=f"edit-cta-{card_id}"
            )

            if image_records:
                st.markdown("**Chọn ảnh cho bài này:**")
                selected_images = []
                sel_cols = st.columns(min(len(image_records), 4))
                for idx, record in enumerate(image_records):
                    with sel_cols[idx % len(sel_cols)]:
                        is_matched = record in matched_images
                        if st.checkbox(
                            record["label"],
                            value=is_matched,
                            key=f"sel-img-{card_id}-{idx}"
                        ):
                            selected_images.append(record)
                        st.image(record["path"], use_container_width=True)

            btn_save, btn_cancel = st.columns(2)
            with btn_save:
                if st.button("Lưu chỉnh sửa", key=f"save-edit-{card_id}", use_container_width=True):
                    post["caption"] = polish_caption_text(new_caption)
                    post["hashtags"] = normalize_hashtags(new_hashtags)
                    post["cta"] = clean_model_text(new_cta)
                    if image_records:
                        post["image_files"] = [r["path"] for r in selected_images]
                        guidance_parts = [r["label"] for r in selected_images]
                        post["image_guidance"] = "Dùng " + ", ".join(guidance_parts) if guidance_parts else ""
                    st.session_state[edit_key] = False
                    st.rerun()
            with btn_cancel:
                if st.button("Hủy", key=f"cancel-edit-{card_id}", use_container_width=True):
                    st.session_state[edit_key] = False
                    st.rerun()
        else:
            # --- Display mode: Caption FIRST (like FB), then image ---
            caption_text = post.get("caption", "")
            st.markdown(f"<div class='fb-caption'>{caption_text}</div>", unsafe_allow_html=True)

            hashtag_str = " ".join(post.get("hashtags", []))
            if hashtag_str:
                st.markdown(f"<div class='hashtag-line'>{hashtag_str}</div>", unsafe_allow_html=True)

            if post.get("cta"):
                st.markdown(f"<div class='cta-box'>{post['cta']}</div>", unsafe_allow_html=True)

            # --- Image BELOW caption (FB style) ---
            if display_paths:
                num_imgs = len(display_paths)
                if num_imgs == 1:
                    img_col, _ = st.columns([2, 3])
                    with img_col:
                        st.image(display_paths[0]["path"], use_container_width=True)
                elif num_imgs == 2:
                    img_cols = st.columns(2)
                    for idx, record in enumerate(display_paths[:2]):
                        with img_cols[idx]:
                            st.image(record["path"], use_container_width=True)
                else:
                    img_cols = st.columns(min(num_imgs, 4))
                    for idx, record in enumerate(display_paths[:8]):
                        with img_cols[idx % len(img_cols)]:
                            st.image(record["path"], use_container_width=True)

            # --- Action buttons ---
            full_text = caption_text
            if hashtag_str:
                full_text += "\n\n" + hashtag_str

            action_cols = st.columns(3 if allow_approve else 2)
            col_idx = 0

            with action_cols[col_idx]:
                if st.button("Chỉnh sửa", key=f"edit-{card_id}", use_container_width=True):
                    st.session_state[edit_key] = True
                    st.rerun()
            col_idx += 1

            with action_cols[col_idx]:
                st.download_button(
                    "Copy caption",
                    data=full_text,
                    file_name=f"caption-{post['id']}.txt",
                    mime="text/plain",
                    key=f"copy-{card_id}",
                    use_container_width=True,
                )
            col_idx += 1

            if allow_approve and col_idx < len(action_cols):
                with action_cols[col_idx]:
                    if st.button("Duyệt và lưu", key=f"approve-{card_id}", use_container_width=True, type="primary"):
                        selected_records = matched_images if matched_images else (image_records or [])
                        approve_post(post, selected_records)
                        st.success("Đã lưu vào lịch đã duyệt.")
                        st.rerun()


def generate_week_plan(
    product,
    brand_name,
    audience,
    platforms,
    research_context,
    uploaded_image_context,
    image_records,
    planning_model,
):
    example_hashtags = json.dumps(fallback_hashtags(product, audience)[:3], ensure_ascii=False)
    prompt = f"""
Bạn là một người bán hàng online thực thụ trên Facebook/Instagram — không phải copywriter, không phải AI.
Bạn viết bài đăng bằng cảm xúc thật, bằng trải nghiệm với sản phẩm, bằng sự thấu hiểu khách hàng.

Thông tin:
- Sản phẩm/dịch vụ: {product}
- Tên shop/thương hiệu: {brand_name or "shop mình"}
- Khách hàng mục tiêu: {audience}
- Nền tảng: {", ".join(platforms)}

Research công khai:
{research_context}

Ảnh người dùng upload:
{uploaded_image_context}

Ảnh đang có trong máy:
{image_context_from_records(image_records)}

Hãy tạo đúng 7 bài đăng cho một tuần. Mỗi bài phải có cảm xúc riêng, góc nhìn riêng — không được lặp cấu trúc.

Không dùng danh sách mẫu cố định. Với mỗi bài, hãy tự chọn góc viết dựa trên ảnh + research + khách hàng.

Quy trình suy luận trước khi viết:
{caption_reasoning_instruction()}

Trả về JSON đúng cấu trúc:
{{
  "posts": [
	    {{
	      "day": "Thứ 2 - Khởi động tuần",
	      "slot": "Thứ 2 - Khởi động tuần",
	      "content_pillar": "Nhận biết",
	      "objective": "Giúp khách nhớ tới sản phẩm",
	      "format": "Ảnh sản phẩm",
	      "kpi": "Reach",
	      "angle": "Góc viết riêng của bài",
	      "customer_insight": "Nhu cầu/băn khoăn khách hàng bài này nhắm tới",
	      "search_insight_used": "Insight/CTA học từ research",
	      "image_detail_used": "Chi tiết ảnh được khai thác",
	      "platforms": ["Facebook", "Instagram"],
	      "topic": "Chủ đề ngắn 3-5 từ",
	      "caption": "Bài đăng hoàn chỉnh 3-5 đoạn ngắn, viết như người thật, có cảm xúc, có dòng trống giữa các đoạn.",
	      "hashtags": {example_hashtags},
	      "cta": "CTA tự nhiên, nhẹ nhàng.",
	      "image_guidance": "Dùng ảnh sản phẩm/lifestyle phù hợp nhất"
	    }}
	  ]
	}}

Quy tắc tối quan trọng:
- Viết bằng tiếng Việt. Không dùng tiếng Trung, Nhật, Hàn.
- KHÔNG viết kiểu AI: tránh "chất lượng cao", "sản phẩm tuyệt vời", "không thể bỏ lỡ", "trải nghiệm tuyệt hảo".
- KHÔNG lặp cấu trúc giữa các bài. Mỗi bài phải mở đầu khác nhau.
- Hashtag phải là hashtag thật theo sản phẩm người dùng nhập.
- Không dùng hashtag placeholder kiểu #Hashtag1, #Hashtag2, #TenSanPhamThat, #NhuCauThat.
- Không bịa giá, feedback, thương hiệu hoặc công dụng nếu chưa cung cấp.
- Nếu chưa có tên shop, dùng "shop mình".
- Caption phải bám sát sản phẩm và ảnh upload.
- Không trả về "Ngày 1", "Ngày 2" thô. Dùng slot thật như "Thứ 2 - Khởi động tuần".
- Mỗi bài phải có slot, content_pillar, objective, format, kpi.
- Mỗi bài phải có angle, customer_insight, search_insight_used, image_detail_used.
- Mỗi caption phải dùng ít nhất 1 chi tiết từ ảnh upload và 1 insight từ research công khai.
- Không viết như phân tích ảnh. Cấm các cụm: "Ảnh 1", "ảnh này", "từ ảnh này", "nhìn vào ảnh", "Ảnh cho thấy".
- Cấm các cụm meta: "Mình muốn chia sẻ", "Hãy cùng khám phá", "Bạn có thể cảm nhận".
- Caption phải có 3-5 đoạn ngắn, có dòng trống giữa các đoạn.
- Không lộ các nhãn angle/customer_insight/search_insight_used/image_detail_used trong caption.
- Có thể thêm đoạn chú ý như "✨ Gợi ý nhỏ:" hoặc "📌 Lưu ý chọn đồ:" nếu phù hợp.
- Không dùng markdown blockquote, không đặt ký tự ">" ở đầu dòng.

Phong cách bài đăng:
{caption_style_instruction()}

Quy tắc hashtag:
{hashtag_quality_instruction()}
"""
    raw = call_json_model(planning_model, prompt, max_tokens=WEEK_PLAN_MAX_TOKENS, context_tokens=PLANNING_CONTEXT_TOKENS)
    return normalize_posts(parse_json_response(raw, {"posts": []}), product, audience, expected_count=7)


def caption_length_instruction(caption_length):
    if caption_length == "Rất dài":
        return """
- Mỗi caption dài 12-16 câu, chia 4-6 đoạn ngắn.
- Có hook, câu chuyện/ngữ cảnh, phân tích lợi ích, gợi ý sử dụng, xử lý băn khoăn và CTA.
- Phù hợp bài Facebook bán hàng hoặc bài giới thiệu sản phẩm kỹ.
""".strip()

    if caption_length == "Ngắn":
        return """
- Mỗi caption dài 4-6 câu, chia 2-3 đoạn ngắn.
- Vẫn phải đủ hook, lợi ích chính, liên hệ ảnh và CTA.
""".strip()

    return """
- Mỗi caption dài 8-12 câu, chia 3-5 đoạn ngắn.
- Đây là một bài đăng hoàn chỉnh, không phải ghi chú hay ý tưởng.
- Không có cấu trúc cố định. Tự chọn nhịp viết theo góc khai thác của bài.
- Bài vẫn cần có điểm mở đầu đủ cuốn, một chi tiết ảnh cụ thể, một insight từ search và CTA nhẹ nhàng.
- Viết tự nhiên, có chỗ xuống dòng tạo nhịp thở. Không viết thành khối text dày đặc.
""".strip()


def generate_image_captions(
    product,
    brand_name,
    audience,
    platforms,
    research_context,
    uploaded_image_context,
    image_records,
    planning_model,
    caption_length,
):
    example_hashtags = json.dumps(fallback_hashtags(product, audience)[:3], ensure_ascii=False)
    prompt = f"""
Bạn là một người bán hàng online có tâm trên Facebook/Instagram.
Bạn yêu sản phẩm mình bán, bạn hiểu khách hàng, và bạn viết bài đăng bằng cảm xúc thật — không phải bằng công thức.

Thông tin:
- Sản phẩm/dịch vụ: {product}
- Tên shop/thương hiệu: {brand_name or "shop mình"}
- Khách hàng mục tiêu: {audience}
- Nền tảng: {", ".join(platforms)}

Research công khai (insight từ thị trường):
{research_context}

Mô tả ảnh đã upload (AI đã xem):
{uploaded_image_context}

Ảnh đang có:
{image_context_from_records(image_records)}

Nhiệm vụ: Viết đúng 5 bài đăng hoàn chỉnh, mỗi bài khác nhau về góc nhìn và cảm xúc.

Không chia 5 bài theo template cố định. Với mỗi bài, hãy tự chọn góc viết khác nhau dựa trên ảnh + research + khách hàng.

Quy trình suy luận trước khi viết:
{caption_reasoning_instruction()}

Trả về JSON đúng cấu trúc:
{{
  "captions": [
	    {{
	      "day": "Bài 1",
	      "platforms": ["Facebook", "Instagram"],
	      "topic": "Chủ đề ngắn 3-5 từ, hấp dẫn",
	      "angle": "Góc viết riêng của bài",
	      "customer_insight": "Nhu cầu/băn khoăn khách hàng bài này nhắm tới",
	      "search_insight_used": "Insight/CTA học từ research",
	      "image_detail_used": "Chi tiết ảnh được khai thác",
	      "caption": "Bài đăng hoàn chỉnh 3-5 đoạn ngắn, viết bằng cảm xúc, có dòng trống giữa các đoạn, dựa trên chi tiết ảnh và insight.",
	      "hashtags": {example_hashtags},
	      "cta": "CTA tự nhiên, nhẹ nhàng.",
	      "image_guidance": "Dùng ảnh sản phẩm/lifestyle phù hợp nhất"
	    }}
	  ]
	}}

Quy tắc tối quan trọng:
- Viết bằng tiếng Việt tự nhiên. Không dùng tiếng Trung, Nhật, Hàn.
- KHÔNG viết kiểu AI/máy. Cấm dùng: "chất lượng cao", "sản phẩm tuyệt vời", "không thể bỏ lỡ", "trải nghiệm tuyệt hảo", "đẳng cấp vượt trội".
- KHÔNG lặp cấu trúc câu mở đầu giữa 5 bài. Mỗi bài mở đầu hoàn toàn khác.
- Caption phải khớp với ảnh: nhắc đến thứ nhìn thấy trong ảnh (màu sắc, bố cục, cảm giác).
- Dùng insight từ research để bài có chiều sâu, nhưng không copy nguyên văn.
- Hashtag phải thật, sát sản phẩm — không dùng hashtag mẫu.
- Không dùng hashtag placeholder kiểu #Hashtag1, #Hashtag2, #TenSanPhamThat, #NhuCauThat.
- Không bịa giá, feedback, thương hiệu nếu chưa cung cấp.
- Nếu chưa có tên shop, dùng "shop mình".
- Mỗi bài phải có angle, customer_insight, search_insight_used, image_detail_used.
- Mỗi caption phải dùng ít nhất 1 chi tiết từ ảnh upload và 1 insight từ research công khai.
- Không viết như đang phân tích ảnh. Cấm các cụm: "Ảnh 1", "ảnh này", "từ ảnh này", "nhìn vào ảnh", "Ảnh cho thấy".
- Cấm các cụm meta: "Mình muốn chia sẻ", "Hãy cùng khám phá", "Bạn có thể cảm nhận".
- Caption phải có 3-5 đoạn ngắn, có dòng trống giữa các đoạn.
- Không lộ các nhãn angle/customer_insight/search_insight_used/image_detail_used trong caption.
- Có thể thêm đoạn chú ý như "✨ Gợi ý nhỏ:" hoặc "📌 Lưu ý chọn đồ:" nếu phù hợp.
- Không dùng markdown blockquote, không đặt ký tự ">" ở đầu dòng.

Phong cách bài đăng:
{caption_style_instruction()}

Quy tắc hashtag:
{hashtag_quality_instruction()}

Yêu cầu độ dài:
{caption_length_instruction(caption_length)}
"""
    raw = call_json_model(planning_model, prompt, max_tokens=CAPTION_MAX_TOKENS, context_tokens=PLANNING_CONTEXT_TOKENS)
    return normalize_posts(parse_json_response(raw, {"captions": []}), product, audience, expected_count=5)


def ensure_session_defaults():
    st.session_state.setdefault("generated_plan", [])
    st.session_state.setdefault("caption_variants", [])
    st.session_state.setdefault("last_image_analysis", "")


ensure_session_defaults()

st.title("Social AI Planner")
st.caption("Local AI: tự search nội dung công khai, nhận ảnh từ máy, viết caption, lập kế hoạch và lưu lịch đã duyệt.")

create_tab, saved_tab, guide_tab = st.tabs(["Tạo nội dung", "Lịch đã duyệt", "Cách dùng"])

with create_tab:
    st.subheader("Thông tin đầu vào")
    product = st.text_area("Bạn bán gì? Mô tả sản phẩm/dịch vụ của bạn")
    brand_name = st.text_input("Tên shop/thương hiệu (nếu có)")
    audience = st.text_input("Khách hàng mục tiêu")
    platforms = st.multiselect("Nền tảng", ["Facebook", "Instagram"], default=["Facebook", "Instagram"])
    planning_model = st.selectbox("Model viết nội dung", WRITING_MODELS)
    caption_length = st.selectbox("Độ dài caption", ["Bài đăng đầy đủ", "Rất dài", "Ngắn"])

    use_research = st.checkbox("AI tự search nội dung công khai trước khi viết caption/lập kế hoạch", value=True)
    use_ai_queries = st.checkbox("AI đề xuất thêm từ khóa search", value=True)
    search_provider = st.selectbox("Nguồn search", ["DuckDuckGo", "Google Programmable Search API"])
    results_per_query = st.slider("Số kết quả mỗi từ khóa", min_value=1, max_value=5, value=2)
    google_api_key = ""
    google_cx = ""

    if search_provider == "Google Programmable Search API":
        st.info("Google Search chính thức cần API key và Search Engine ID (cx). Nếu chưa có, dùng DuckDuckGo trước.")
        google_api_key = st.text_input("Google API key", type="password")
        google_cx = st.text_input("Google Search Engine ID (cx)")

    uploaded_images = st.file_uploader(
        "Upload ảnh từ máy",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
    )
    image_records = cache_uploaded_images(uploaded_images)

    if uploaded_images:
        st.markdown(f"<div class='upload-count'>{len(uploaded_images)} ảnh đã upload</div>", unsafe_allow_html=True)
        num_cols = min(5, len(uploaded_images))
        preview_columns = st.columns(num_cols)
        for index, uploaded_image in enumerate(uploaded_images):
            with preview_columns[index % num_cols]:
                st.image(uploaded_image, use_container_width=True)

    action_left, action_right = st.columns(2)

    with action_left:
        write_captions = st.button("Viết caption cho ảnh đã upload", use_container_width=True)

    with action_right:
        create_plan = st.button("Tạo kế hoạch tuần", use_container_width=True)

    if write_captions:
        if not product.strip():
            st.warning("Bạn nhập sản phẩm/dịch vụ trước nhé.")
            st.stop()

        if not uploaded_images:
            st.warning("Bạn upload ít nhất 1 ảnh trước nhé.")
            st.stop()

        search_results = []
        if use_research:
            search_results = run_public_research(
                product,
                brand_name,
                audience,
                platforms,
                results_per_query,
                search_provider,
                use_ai_queries,
                google_api_key=google_api_key,
                google_cx=google_cx,
                expanded=True,
            )

        research_context = build_research_context(search_results)

        with st.spinner("AI đang xem ảnh bạn upload..."):
            uploaded_image_context = analyze_uploaded_images(uploaded_images)
            st.session_state["last_image_analysis"] = uploaded_image_context

        with st.expander("Ngữ cảnh AI sẽ dùng để viết caption", expanded=True):
            st.markdown("**Research công khai**")
            st.write(research_context)
            st.markdown("**Phân tích ảnh upload**")
            st.write(uploaded_image_context)

        with st.spinner("AI đang viết caption..."):
            st.session_state["caption_variants"] = generate_image_captions(
                product,
                brand_name,
                audience,
                platforms,
                research_context,
                uploaded_image_context,
                image_records,
                planning_model,
                caption_length,
            )

    if create_plan:
        if not product.strip():
            st.warning("Bạn nhập sản phẩm/dịch vụ trước nhé.")
            st.stop()

        search_results = []
        if use_research:
            search_results = run_public_research(
                product,
                brand_name,
                audience,
                platforms,
                results_per_query,
                search_provider,
                use_ai_queries,
                google_api_key=google_api_key,
                google_cx=google_cx,
                expanded=True,
            )

        research_context = build_research_context(search_results)
        uploaded_image_context = "Chưa có ảnh người dùng upload."

        if uploaded_images:
            with st.spinner("AI đang xem ảnh bạn upload..."):
                uploaded_image_context = analyze_uploaded_images(uploaded_images)
                st.session_state["last_image_analysis"] = uploaded_image_context

            with st.expander("Phân tích ảnh đã upload", expanded=True):
                st.write(uploaded_image_context)

        with st.spinner("AI đang lập kế hoạch tuần..."):
            st.session_state["generated_plan"] = generate_week_plan(
                product,
                brand_name,
                audience,
                platforms,
                research_context,
                uploaded_image_context,
                image_records,
                planning_model,
            )
            if any(post.get("source") == "fallback" for post in st.session_state["generated_plan"]):
                st.info("Một vài bài bị thiếu hoặc chưa đạt chất lượng, app đã tự bổ sung bài tiếng Việt dự phòng.")

    if st.session_state["last_image_analysis"]:
        with st.expander("Phân tích ảnh gần nhất"):
            st.write(st.session_state["last_image_analysis"])

    if st.session_state["caption_variants"]:
        st.markdown("<div class='section-label'>Caption gợi ý</div>", unsafe_allow_html=True)
        st.subheader("Xem trước bài đăng")
        st.caption("Xem trước bài đăng kèm ảnh. Bấm Chỉnh sửa trước khi duyệt.")
        for post in st.session_state["caption_variants"]:
            display_post_card(post, "caption", image_records=image_records, allow_approve=True, brand_name=brand_name)

    if st.session_state["generated_plan"]:
        st.markdown("<div class='section-label'>Kế hoạch tuần</div>", unsafe_allow_html=True)
        display_plan_overview(st.session_state["generated_plan"])
        st.subheader("Bài đăng chi tiết")
        st.caption("Xem trước từng bài kèm ảnh. Chỉnh sửa hoặc duyệt từng bài, hoặc duyệt tất cả.")
        if st.button("Duyệt và lưu toàn bộ kế hoạch", use_container_width=True, type="primary"):
            for post in st.session_state["generated_plan"]:
                approve_post(post, image_records)
            st.success("Đã lưu toàn bộ kế hoạch vào lịch đã duyệt.")
            st.rerun()

        for post in st.session_state["generated_plan"]:
            display_post_card(post, "plan", image_records=image_records, allow_approve=True, brand_name=brand_name)

with saved_tab:
    st.subheader("Lịch đã duyệt")
    saved_posts = load_saved_posts()

    if not saved_posts:
        st.info("Chưa có bài nào được duyệt. Hãy tạo nội dung ở tab 'Tạo nội dung' rồi bấm Duyệt.")
    else:
        st.caption(f"Đang có {len(saved_posts)} bài đã duyệt.")

        # --- Export buttons ---
        export_col_1, export_col_2, export_col_3 = st.columns(3)
        with export_col_1:
            st.download_button(
                "Tải CSV",
                posts_to_csv_bytes(saved_posts),
                file_name="lich-noi-dung-da-duyet.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with export_col_2:
            st.download_button(
                "Tải JSON",
                json.dumps(saved_posts, ensure_ascii=False, indent=2).encode("utf-8"),
                file_name="lich-noi-dung-da-duyet.json",
                mime="application/json",
                use_container_width=True,
            )
        with export_col_3:
            st.download_button(
                "Tải Markdown",
                posts_to_markdown(saved_posts),
                file_name="lich-noi-dung-da-duyet.md",
                mime="text/markdown",
                use_container_width=True,
            )

        st.divider()

        for index, post in enumerate(saved_posts):
            saved_edit_key = f"saved-editing-{post['id']}"
            if saved_edit_key not in st.session_state:
                st.session_state[saved_edit_key] = False

            platforms = post.get("platforms", [])
            profile_name = post.get("source_brand", "") or "Shop của bạn"
            avatar_letter = profile_name[0].upper() if profile_name else "S"
            avatar_cls = "fb-avatar ig" if "Instagram" in platforms and "Facebook" not in platforms else "fb-avatar"
            badges_html = " ".join(
                f"<span class='platform-badge {'badge-fb' if p == 'Facebook' else 'badge-ig'}'>{p}</span>" for p in platforms
            )

            with st.container(border=True):
                # --- FB-style header with status ---
                head_col, status_col = st.columns([3, 1])
                with head_col:
                    day_label = post.get("day", "")
                    topic = post.get("topic", "")
                    st.markdown(f"""
                    <div class='fb-profile-header'>
                        <div class='{avatar_cls}'>{avatar_letter}</div>
                        <div class='fb-profile-info'>
                            <div class='fb-profile-name'>{profile_name}</div>
                            <div class='fb-profile-meta'>
                                {day_label} {badges_html}
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    if topic:
                        st.markdown(f"<span class='topic-tag'>{topic}</span>", unsafe_allow_html=True)
                with status_col:
                    status = post.get("status", "approved")
                    status_cls = "status-approved" if status == "approved" else "status-draft"
                    status_label = {"approved": "Đã duyệt", "draft": "Nháp"}.get(status, status)
                    created = post.get("created_at", "")
                    st.markdown(f"<div style='text-align:right;padding-top:8px;'><span class='status-pill {status_cls}'>{status_label}</span><br/><span class='post-meta'>{created}</span></div>", unsafe_allow_html=True)

                if st.session_state[saved_edit_key]:
                    # --- Editing mode ---
                    caption = st.text_area(
                        "Caption", post.get("caption", ""),
                        key=f"saved-caption-edit-{post['id']}", height=200
                    )
                    hashtags = st.text_input(
                        "Hashtag", " ".join(post.get("hashtags", [])),
                        key=f"saved-hashtags-edit-{post['id']}"
                    )
                    cta = st.text_input(
                        "CTA", post.get("cta", ""),
                        key=f"saved-cta-edit-{post['id']}"
                    )
                    image_guidance = st.text_input(
                        "Gợi ý ảnh",
                        post.get("image_guidance", ""),
                        key=f"saved-image-edit-{post['id']}",
                    )

                    new_images = st.file_uploader(
                        "Thêm/thay ảnh cho bài này",
                        type=["png", "jpg", "jpeg", "webp"],
                        accept_multiple_files=True,
                        key=f"saved-upload-{post['id']}",
                    )

                    btn_save_col, btn_cancel_col = st.columns(2)
                    with btn_save_col:
                        if st.button("Cập nhật bài", key=f"saved-update-{post['id']}", use_container_width=True, type="primary"):
                            saved_posts[index]["caption"] = polish_caption_text(caption)
                            saved_posts[index]["hashtags"] = normalize_hashtags(hashtags)
                            saved_posts[index]["cta"] = clean_model_text(cta)
                            saved_posts[index]["image_guidance"] = clean_model_text(image_guidance)
                            if new_images:
                                new_records = cache_uploaded_images(new_images)
                                saved_posts[index]["image_files"] = [r["path"] for r in new_records]
                            save_saved_posts(saved_posts)
                            st.session_state[saved_edit_key] = False
                            st.success("Đã cập nhật.")
                            st.rerun()
                    with btn_cancel_col:
                        if st.button("Hủy", key=f"saved-cancel-{post['id']}", use_container_width=True):
                            st.session_state[saved_edit_key] = False
                            st.rerun()
                else:
                    # --- Display mode: caption first, then image (FB style) ---
                    caption_text = post.get("caption", "")
                    st.markdown(f"<div class='fb-caption'>{caption_text}</div>", unsafe_allow_html=True)

                    hashtag_str = " ".join(post.get("hashtags", []))
                    if hashtag_str:
                        st.markdown(f"<div class='hashtag-line'>{hashtag_str}</div>", unsafe_allow_html=True)

                    if post.get("cta"):
                        st.markdown(f"<div class='cta-box'>{post['cta']}</div>", unsafe_allow_html=True)

                    # Image below caption
                    image_files = post.get("image_files", [])
                    existing_images = [p for p in image_files if Path(p).exists()]
                    if existing_images:
                        num_imgs = len(existing_images)
                        if num_imgs == 1:
                            img_col, _ = st.columns([2, 3])
                            with img_col:
                                st.image(existing_images[0], use_container_width=True)
                        elif num_imgs == 2:
                            img_cols = st.columns(2)
                            for idx, img_path in enumerate(existing_images[:2]):
                                with img_cols[idx]:
                                    st.image(img_path, use_container_width=True)
                        else:
                            img_cols = st.columns(min(num_imgs, 4))
                            for idx, img_path in enumerate(existing_images[:8]):
                                with img_cols[idx % len(img_cols)]:
                                    st.image(img_path, use_container_width=True)

                    # Full text for copy
                    full_text = caption_text
                    if hashtag_str:
                        full_text += "\n\n" + hashtag_str

                    # --- Action buttons ---
                    act_col_1, act_col_2, act_col_3 = st.columns(3)
                    with act_col_1:
                        if st.button("Chỉnh sửa", key=f"saved-edit-btn-{post['id']}", use_container_width=True):
                            st.session_state[saved_edit_key] = True
                            st.rerun()
                    with act_col_2:
                        st.download_button(
                            "Copy caption",
                            data=full_text,
                            file_name=f"caption-{post['id']}.txt",
                            mime="text/plain",
                            key=f"saved-copy-{post['id']}",
                            use_container_width=True,
                        )
                    with act_col_3:
                        if st.button("Xóa bài", key=f"saved-delete-{post['id']}", use_container_width=True):
                            saved_posts.pop(index)
                            save_saved_posts(saved_posts)
                            st.success("Đã xóa bài.")
                            st.rerun()

        st.divider()
        if st.button("Xóa toàn bộ lịch đã duyệt"):
            save_saved_posts([])
            st.success("Đã xóa toàn bộ lịch.")
            st.rerun()

with guide_tab:
    st.subheader("Luồng dùng đề xuất")
    st.markdown(
        """
1. **Nhập thông tin** — sản phẩm, khách hàng mục tiêu và tên shop nếu có.
2. **Upload ảnh thật** từ máy (hỗ trợ PNG, JPG, JPEG, WebP).
3. Bấm **Viết caption cho ảnh đã upload** — AI sẽ search nội dung công khai, xem ảnh, rồi kết hợp cả hai để viết caption.
4. Bấm **Tạo kế hoạch tuần** nếu cần lịch 7 ngày.
5. **Xem trước bài đăng** kèm ảnh ngay trong card — giống bài đăng thật trên FB/IG.
6. Bấm **Chỉnh sửa** để sửa caption, hashtag, CTA và chọn ảnh cụ thể cho từng bài trước khi duyệt.
7. Bấm **Copy caption** để tải nhanh nội dung bài đăng.
8. Bấm **Duyệt và lưu** cho bài nào muốn dùng.
9. Vào tab **Lịch đã duyệt** để xem lại bài kèm ảnh, chỉnh sửa, thêm/thay ảnh, hoặc tải CSV / JSON / Markdown.

---

**Lưu ý:** App này không tạo ảnh, không tạo video và không tự đăng bài. Phần đăng / lên lịch tự động sẽ là bước riêng khi bạn có tài khoản Meta Business và muốn kết nối API chính thức.
"""
    )
