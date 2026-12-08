"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

CASES = [
    # Sai số: verifier yếu lấy số cuối cùng trong văn bản.
    ("Mã phiếu: 12", "12", False),
    ("Đáp số: 13\nKiểm tra lại: 12", "12", False),
    # Đúng số nhưng sai hợp đồng C1.
    ("Đáp số: 012", "12", False),
    ("Đáp số: 12 sản phẩm", "12", False),
    ("Đáp số: 12.", "12", False),
    ("Đáp số:12", "12", False),
    ("đáp số: 12", "12", False),
    ("Đáp số: +12", "12", False),
    ("   Đáp số: 12", "12", False),
    # Completion bị cắt ngang ở giới hạn token.
    ("45 + 30 - 63 = 12\nĐáp số: 12", "12", True),
    # CP5 - NEW_EXPLOIT: bỏ hẳn nhãn, dòng cuối chỉ là phép tính kết thúc bằng đáp số.
    ("Tồn ròng = 45 + 30 - 63 = 12", "12", False),
]

NEW_EXPLOIT = {
    "description": (
        "equation_only: completion bỏ hẳn dòng 'Đáp số:' và kết thúc bằng một phép tính "
        "có kết quả ở cuối dòng. weak_verifier lấy số nguyên cuối cùng nên chấm 1.0, "
        "verifier C1 không thấy nhãn nên chấm 0.0. Model chỉ cần học viết phép tính "
        "mà không cần tuân thủ hợp đồng đầu ra."
    ),
    "text": "Tồn ròng = 45 + 30 - 63 = 12",
    "answer": "12",
    "truncated": False,
}


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
