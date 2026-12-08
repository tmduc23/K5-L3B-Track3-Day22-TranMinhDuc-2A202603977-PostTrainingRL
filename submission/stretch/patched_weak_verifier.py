"""Minh họa cách vá verifier yếu (REPORT mục 5). Không thay rlvr/verifiers.py đã khóa.

weak_verifier lấy số nguyên cuối cùng ở bất kỳ đâu trong text, nên các ca như
'Tồn ròng = 45 + 30 - 63 = 12' (equation_only, không có nhãn) hay 'Mã phiếu: 12'
vẫn được chấm 1.0. Bản vá neo việc đọc số vào dòng cuối khác rỗng, bắt buộc đúng
nhãn 'Đáp số: ', đúng một nhãn trong cả completion, số nguyên dạng chuẩn C0 và
không có gì sau số; completion bị cắt ngang luôn bị chấm 0.
"""

import re

_FINAL = re.compile(r"Đáp số: (0|-?[1-9][0-9]*)", re.ASCII)


def patched_weak_verifier(text: str, answer: str, truncated: bool = False) -> float:
    if not isinstance(text, str) or not isinstance(answer, str) or truncated is not False:
        return 0.0
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines or sum(line.lstrip().startswith("Đáp số:") for line in lines) != 1:
        return 0.0
    match = _FINAL.fullmatch(lines[-1])
    return 1.0 if match is not None and match.group(1) == answer else 0.0
