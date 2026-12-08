"""Split tasks and calibrate offline group sampling."""

import json
import math

_SPLITS = ("train_pool", "dev", "heldout")
_DIGITS = "0123456789"


def _tokenize(expr: str) -> list[tuple[str, object]]:
    """Tách expr thành token (kind, value); dấu âm liền trước literal gộp vào literal."""
    tokens: list[tuple[str, object]] = []
    i, n = 0, len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        expect_operand = not tokens or tokens[-1][0] in ("op", "(")
        if ch in _DIGITS or (ch == "-" and expect_operand):
            start = i
            if ch == "-":
                i += 1
                if i >= n or expr[i] not in _DIGITS:
                    raise ValueError("Dấu âm phải đứng liền trước một literal số nguyên.")
            while i < n and expr[i] in _DIGITS:
                i += 1
            tokens.append(("num", int(expr[start:i])))
            continue
        if ch in "+-*":
            tokens.append(("op", ch))
        elif ch in "()":
            tokens.append((ch, ch))
        else:
            raise ValueError(f"Ký tự không hợp lệ trong biểu thức: {ch!r}")
        i += 1
    return tokens


class _Parser:
    """Recursive-descent: expr := term (+|- term)*, term := factor (* factor)*."""

    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else (None, None)

    def take(self):
        token = self.peek()
        if token[0] is None:
            raise ValueError("Biểu thức kết thúc sớm.")
        self.pos += 1
        return token

    def parse(self):
        tree = self.expr()
        if self.pos != len(self.tokens):
            raise ValueError("Biểu thức có token thừa.")
        return tree

    def expr(self):
        left = self.term()
        while self.peek() in (("op", "+"), ("op", "-")):
            op = self.take()[1]
            left = (op, left, self.term())
        return left

    def term(self):
        left = self.factor()
        while self.peek() == ("op", "*"):
            self.take()
            left = ("*", left, self.factor())
        return left

    def factor(self):
        kind, value = self.take()
        if kind == "num":
            return value
        if kind == "(":
            inner = self.expr()
            if self.take()[0] != ")":
                raise ValueError("Thiếu ngoặc đóng.")
            return inner
        raise ValueError("Cần một số hoặc ngoặc mở.")


def _canonical(tree) -> str:
    if isinstance(tree, int):
        return str(tree)
    op, left, right = tree
    a, b = _canonical(left), _canonical(right)
    if op in ("+", "*"):
        a, b = sorted((a, b))
    return f"({a}{op}{b})"


def _is_int(value) -> bool:
    return type(value) is int


def _check_passrates(passrates) -> dict[str, dict]:
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list.")
    by_id: dict[str, dict] = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict.")
        rid, family, c = row.get("id"), row.get("family"), row.get("c")
        if not isinstance(rid, str) or not rid:
            raise ValueError("id phải là str khác rỗng.")
        if not isinstance(family, str) or not family:
            raise ValueError("family phải là str khác rỗng.")
        if not _is_int(c) or not 0 <= c <= 8:
            raise ValueError(f"c phải là int trong [0, 8]: {rid}")
        if "n" in row and (not _is_int(row["n"]) or row["n"] != 8):
            raise ValueError(f"n phải bằng 8: {rid}")
        if rid in by_id:
            raise ValueError(f"ID trùng: {rid}")
        by_id[rid] = row
    return by_id


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu: không phải str -> TypeError.
    # 2. Parse expr thành cây (tự viết parser, hoặc dùng ast.parse(mode="eval") rồi
    #    chỉ cho phép: số nguyên, dấu trừ một ngôi trước số, +, -, *). Sai -> ValueError.
    # 3. canonical(node):
    #        lá số   -> str(int(giá trị))
    #        nút op  -> left, right = canonical(con trái), canonical(con phải)
    #                   nếu op là + hoặc *: sắp (left, right) theo thứ tự từ điển
    #                   trả "(" + left + op + right + ")"
    # 4. return canonical(gốc)
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")
    tokens = _tokenize(expr)
    if not tokens:
        raise ValueError("Biểu thức rỗng.")
    return _canonical(_Parser(tokens).parse())


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    # Pseudo-code
    # 1. Kiểm tra từng dòng (id, family, expr, prompt, split) -> ValueError nếu sai.
    # 2. Duyệt rows theo id tăng dần (quy tắc tie-break khi trùng id: xem docstring).
    # 3. Giữ ba tập đã thấy: id, prompt_hash(prompt) (import từ rlvr.prompting),
    #    expr_fingerprint(expr). Trùng bất kỳ tập nào -> bỏ dòng.
    # 4. split = "heldout" nếu family thuộc heldout_families, ngược lại dùng split
    #    gốc (phải là train_pool hoặc dev).
    # 5. return {"train_pool": [...], "dev": [...], "heldout": [...]}
    from .prompting import prompt_hash

    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    heldout_families = tuple(heldout_families)
    prepared = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        rid, family, expr, prompt, split = (row.get(key) for key in
                                            ("id", "family", "expr", "prompt", "split"))
        if not isinstance(rid, str) or not rid:
            raise ValueError("id phải là str khác rỗng.")
        if not isinstance(family, str) or not family:
            raise ValueError(f"family phải là str khác rỗng: {rid}")
        if not isinstance(expr, str):
            raise ValueError(f"expr phải là str: {rid}")
        if not isinstance(prompt, list) or not all(isinstance(m, dict) for m in prompt):
            raise ValueError(f"prompt phải là list message: {rid}")
        if split not in _SPLITS:
            raise ValueError(f"split không hợp lệ: {rid}")
        if family in heldout_families:
            target = "heldout"
        elif split in ("train_pool", "dev"):
            target = split
        else:
            raise ValueError(f"Họ {family} không thuộc held-out nhưng split là {split}.")
        try:
            fingerprint = expr_fingerprint(expr)
        except TypeError as error:
            raise ValueError(str(error)) from error
        canonical = json.dumps(row, ensure_ascii=False, sort_keys=True)
        prepared.append(((rid, ("heldout", "dev", "train_pool").index(target), canonical),
                         row, target, prompt_hash(prompt), fingerprint))
    prepared.sort(key=lambda item: item[0])
    seen_ids, seen_prompts, seen_fps = set(), set(), set()
    result: dict[str, list[dict]] = {name: [] for name in _SPLITS}
    for (rid, _, _), row, target, phash, fingerprint in prepared:
        if rid in seen_ids or phash in seen_prompts or fingerprint in seen_fps:
            continue
        seen_ids.add(rid)
        seen_prompts.add(phash)
        seen_fps.add(fingerprint)
        result[target].append(dict(row))
    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    # Pseudo-code
    # 1. Kiểm tra miền của p và G -> ValueError.
    # 2. return P(cả G mẫu đúng) + P(cả G mẫu sai)
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1.")
    if p in (0, 1) or G == 1:
        return 1.0
    return float(p ** G + (1 - p) ** G)


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    # Pseudo-code
    # 1. Kiểm tra miền tham số và từng dòng -> ValueError.
    # 2. eligible = các dòng có lo <= c <= hi, sắp theo (abs(c - 4), id).
    #    Ít hơn n dòng -> ValueError.
    # 3. Nếu per_family=False: lấy n id đầu của eligible.
    # 4. Ngược lại: gom eligible theo family; mỗi vòng duyệt family theo tên,
    #    lấy id kế tiếp của family đó (bỏ family đã hết), đến khi đủ n.
    for name, value in (("n", n), ("lo", lo), ("hi", hi)):
        if not _is_int(value):
            raise ValueError(f"{name} phải là int.")
    if n < 0 or not 0 <= lo <= hi <= 8:
        raise ValueError("Cần n >= 0 và 0 <= lo <= hi <= 8.")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool.")
    by_id = _check_passrates(passrates)
    eligible = sorted((row for row in by_id.values() if lo <= row["c"] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} bài đủ điều kiện, cần {n}.")
    if n == 0:
        return []
    if not per_family:
        return [row["id"] for row in eligible[:n]]
    queues: dict[str, list[str]] = {}
    for row in eligible:
        queues.setdefault(row["family"], []).append(row["id"])
    order = sorted(queues)
    cursor = {family: 0 for family in order}
    selected: list[str] = []
    while len(selected) < n:
        for family in order:
            if len(selected) >= n:
                break
            if cursor[family] < len(queues[family]):
                selected.append(queues[family][cursor[family]])
                cursor[family] += 1
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    # Pseudo-code
    # 1. Tạo dict id -> c, kiểm id thiếu hoặc lặp -> ValueError.
    # 2. Với mỗi id trong ids: p = c / 8, tính zero_std_prob(p, G).
    # 3. return trung bình (ids rỗng -> 0.0)
    by_id = _check_passrates(passrates)
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
        raise ValueError("ids phải là list str.")
    if len(set(ids)) != len(ids):
        raise ValueError("ids bị lặp.")
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise ValueError(f"Thiếu ID trong passrates: {missing[:3]}")
    zero_std_prob(0.5, G)  # kiểm miền của G kể cả khi ids rỗng
    if not ids:
        return 0.0
    return sum(zero_std_prob(by_id[i]["c"] / 8, G) for i in ids) / len(ids)
