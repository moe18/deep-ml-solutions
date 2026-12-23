# --- cell 1 ---
# BEGIN OPTIMIZER
def optimize(root):
    """DAG simplification, specialization and modular index algebra."""
    import math
    low, high = -(1 << 31), (1 << 31) - 1
    best = root
    ranks = {}
    sizes = {}

    def rank(x):
        return ranks.setdefault(x, len(ranks))

    def size(x):
        if x not in sizes:
            sizes[x] = x.size()
        return sizes[x]

    def wrap(i):
        return (i - low) % (1 << 32) + low

    def const(i):
        return UOp.const(wrap(i))

    def val(x):
        return x.arg if x.op == "CONST" else None

    def bounds(x):
        if x.bounds is None:
            return low, high
        l, h = x.bounds
        return low if l is None else l, high if h is None else h

    def node(op, a, b):
        if op in ("ADD", "MUL", "XOR", "MAX"):
            if (a.op == "CONST", rank(a)) > (b.op == "CONST", rank(b)):
                a, b = b, a
        return UOp(op, (a, b))

    def scale(a, k):
        k = wrap(k)
        return a if k == 1 else const(0) if not k else node("MUL", a, const(k))

    def plus(a, b):
        return b if val(a) == 0 else a if val(b) == 0 else node("ADD", a, b)

    # Collect coefficients in Z/(2**32). Treat nonlinear terms as atoms.
    forms = {}
    def linear(x):
        if x in forms:
            return forms[x]
        d, c = {x: 1}, 0
        if x.op == "CONST":
            d, c = {}, x.arg
        elif x.op == "ADD":
            p, u = linear(x.src[0])
            q, v = linear(x.src[1])
            d, c = p.copy(), wrap(u + v)
            for t, k in q.items():
                d[t] = wrap(d.get(t, 0) + k)
                if not d[t]:
                    del d[t]
        elif x.op in ("MUL", "SHL") and val(x.src[1]) is not None:
            k = val(x.src[1])
            if x.op == "SHL":
                k = 1 << k
            p, u = linear(x.src[0])
            d, c = {t: wrap(k*v) for t,v in p.items() if wrap(k*v)}, wrap(k*u)
        forms[x] = d, c
        return d, c

    def build(d, c):
        groups = {}
        for t in sorted(d, key=rank):
            k = wrap(d[t])
            if k:
                groups[k] = plus(groups[k], t) if k in groups else t
        y = const(0)
        for k, t in groups.items():
            y = plus(y, scale(t, k))
        return plus(y, const(c))

    def interval(d, c):
        l = h = c
        for t, k in d.items():
            a, b = bounds(t)
            l += min(a*k, b*k)
            h += max(a*k, b*k)
        return l, h

    def combine(x):
        terms, c = linear(x)
        d = terms.copy()
        # k*(a % m) + k*m*(a // m) == k*a, even under wrap.
        for t in terms:
            if t.op != "MOD" or t not in d:
                continue
            a, m = t.src
            if val(m) is None or not val(m):
                continue
            q = node("DIV", a, m)
            if q in d:
                k = d.pop(t)
                d[q] = wrap(d[q] - k*m.arg)
                d[a] = wrap(d.get(a, 0) + k)
            elif m.arg > 0:
                # Fuse adjacent mixed-radix digits into a larger remainder.
                for digit in list(d):
                    if digit.op != "MOD" or digit.src[0] is not q:
                        continue
                    n = val(digit.src[1])
                    if n and n > 0 and m.arg*n <= high and d[digit] == wrap(d[t]*m.arg):
                        k = d.pop(t)
                        del d[digit]
                        rem = node("MOD", a, const(m.arg*n))
                        d[rem] = wrap(d.get(rem,0)+k)
                        break
        return build(d, c)

    def split(x, a, m):
        op = x.op
        l, h = bounds(a)
        if l // m == h // m:
            return const(l // m) if op == "DIV" else plus(a, const(-(l//m)*m))
        if a.op in ("DIV", "MOD") and val(a.src[1]) is not None:
            b, n = a.src[0], a.src[1].arg
            if n > 0 and m > 0:
                if op == a.op == "DIV" and m*n <= high:
                    return node("DIV", b, const(m*n))
                if op == a.op == "MOD" and n % m == 0:
                    return node("MOD", b, const(m))
        if m <= 0:
            return x
        d, c = linear(a)
        l, h = interval(d, c)
        safe = low <= l and h <= high
        # (k*x + b) // m or % m with a common positive factor.
        if safe and len(d) == 1:
            for t, k in d.items():
                g = math.gcd(k,m)
                if g > 1 and c % g == 0 and g < m:
                    inner = plus(scale(t,k//g), const(c//g))
                    reduced = node(op,inner,const(m//g))
                    candidate = reduced if op == "DIV" else scale(reduced,g)
                    if size(candidate) < size(x):
                        return candidate
        if not safe and (op == "DIV" or (1 << 32) % m):
            return x
        # Separate multiples of m from a bounded residual. Try both
        # nonnegative and centered residues for negative coefficients.
        for centered in (False, True):
            r, q = {}, {}
            for t, k in d.items():
                v = k % m
                if centered and v * 2 > m:
                    v -= m
                if v:
                    r[t] = v
                if k != v:
                    q[t] = (k-v)//m
            u, v = interval(r, c % m)
            if u // m == v // m:
                if op == "DIV":
                    return build(q, c//m + u//m)
                return build(r, c%m - (u//m)*m)
            if op == "MOD" and low <= u and v <= high and (q or c != c%m):
                y = node("MOD", build(r, c%m), const(m))
                if size(y) < size(x):
                    return y
        return x

    def simplify(x, algebra):
        op, s, dt = x.op, x.src, x.dtype
        if op == "CONST":
            return x
        if not x.shape:
            if dt != "f32":
                l, h = bounds(x)
                if l == h:
                    return UOp.const(bool(l) if dt == "bool" else int(l))
            if not x.params:
                z = x.evaluate({})
                return UOp.const(float(z) if dt == "f32" else bool(z) if dt == "bool" else int(z))
        if not s:
            return x
        a = s[0]
        if op in ("INDEX", "SHRINK"):
            i = s[1]
            if a.op == "SHRINK":
                return UOp(op, (a.src[0], plus(a.src[1], i)), x.arg)
            if op == "SHRINK" and a.shape == x.shape:
                return a
            if a.op == "STACK":
                if val(i) is not None:
                    j = i.arg
                    if op == "INDEX":
                        return a.src[j]
                    return UOp("STACK", a.src[j:j+x.arg])
                if op == "INDEX":
                    l, h = bounds(i)
                    if 0 <= l <= h < len(a.src):
                        items = a.src[l:h+1]
                        if all(t is items[0] for t in items):
                            return items[0]
                        if dt == "i32" and all(t.op == "CONST" for t in items):
                            k = items[1].arg - items[0].arg
                            if all(wrap(items[0].arg + k*j) == t.arg for j,t in enumerate(items)):
                                return plus(scale(i, k), const(items[0].arg - k*l))
                        if len(items) == 2:
                            return UOp("WHERE", (node("CMPLT", i, const(h)), items[0], items[1]))
        if op == "WHERE":
            b, c = s[1:]
            if b is c or val(a) is True:
                return b
            if val(a) is False:
                return c
            if a.op == "XOR" and val(a.src[1]) is True:
                return UOp("WHERE", (a.src[0], c, b))
            if b.op == "WHERE" and b.src[0] is a:
                return UOp("WHERE", (a, b.src[1], c))
            if c.op == "WHERE" and c.src[0] is a:
                return UOp("WHERE", (a, b, c.src[2]))
            if not x.shape:
                if val(b) == 1 and val(c) == 0 and dt != "f32":
                    return a if dt == "bool" else UOp("CAST", (a,), dt)
                if dt == "bool":
                    if val(b) is True or b is a:
                        return node("MAX", a, c)
                    if val(b) is False and val(c) is True:
                        return node("XOR", a, UOp.const(True))
                if a.op == "CMPLT" and a.src == (c,b) and dt != "f32":
                    return node("MAX", b, c)
        if x.shape:
            return x
        if op == "CAST":
            if a.dtype == dt:
                return a
            if a.op == "CAST":
                t = a.src[0]
                if t.dtype == "bool":
                    return t if dt == "bool" else UOp("CAST", (t,), dt)
                if t.dtype == "i32" and a.dtype == "f32":
                    l, h = bounds(t)
                    if dt == "bool":
                        return UOp("CAST", (t,), dt)
                    if dt == "i32" and -(1<<24) <= l and h <= 1<<24:
                        return t
                if t.dtype == "i32" and a.dtype == "bool" and dt == "i32":
                    l, h = bounds(t)
                    if 0 <= l and h <= 1:
                        return t
            if dt == "i32" and a.op == "TRUNC":
                return UOp("CAST", a.src, dt)
        if op == "TRUNC" and (a.op == "TRUNC" or (a.op == "CAST" and a.src[0].dtype != "f32")):
            return a
        if op not in ("ADD","MUL","DIV","MOD","SHL","MAX","XOR","CMPLT"):
            return x
        b = s[1]
        k = val(b)
        if op == "CMPLT" and a is b:
            return UOp.const(False)
        if op == "MAX" and a is b:
            return a
        if a.dtype == "f32":
            # Signed zero rules out x + (+0). Never reassociate float ops.
            if op in ("MUL","DIV") and k == 1.0:
                return a
            if op == "ADD" and k == 0.0 and math.copysign(1.0,k) < 0:
                return a
            if op == "MAX" and k == float("-inf"):
                return a
            return x
        al, ah = bounds(a)
        bl, bh = bounds(b)
        if op == "CMPLT":
            if ah < bl or al >= bh:
                return UOp.const(ah < bl)
            if a.dtype == "bool" and val(a) is False:
                return b
            if a.dtype == "i32" and algebra:
                d, c = linear(a)
                e, f = linear(b)
                l, h = interval(d,c)
                u, v = interval(e,f)
                if low <= min(l,u) and max(h,v) <= high:
                    diff = d.copy()
                    for t, coeff in e.items():
                        diff[t] = diff.get(t,0)-coeff
                    l, h = interval(diff,c-f)
                    if h < 0 or l >= 0:
                        return UOp.const(h < 0)
        if op == "MAX":
            if al >= bh:
                return a
            if bl >= ah:
                return b
        if op in ("ADD","XOR","SHL") and k == 0:
            return a
        if op == "MUL" and k in (0,1):
            return b if k == 0 else a
        if op in ("DIV","MOD"):
            if a is b or val(a) == 0:
                return const(int(op == "DIV" and a is b))
            if k == 1 or k == -1:
                return scale(a,k) if op == "DIV" else const(0)
            if k:
                return split(x,a,k)
        if op == "XOR" and a is b:
            return UOp.const(False) if dt == "bool" else const(0)
        if algebra and op in ("XOR","MAX","MUL"):
            pending, terms, seen = [x], {}, set()
            c = 1 if op == "MUL" else 0
            steps = 0
            while pending:
                t = pending.pop()
                steps += 1
                if steps > 256:
                    return x
                if t.op == op:
                    pending.extend(t.src)
                elif t.op == "CONST":
                    if op == "MAX":
                        c = max(c,t.arg) if seen else t.arg
                        seen.add(t)
                    else:
                        c = wrap(c*t.arg) if op == "MUL" else c ^ t.arg
                else:
                    terms[t] = terms.get(t,0)+1
            parts = []
            for t in sorted(terms,key=rank):
                count = terms[t]
                parts.extend([t]*(count if op == "MUL" else count%2 if op == "XOR" else 1))
            if op == "MAX" and seen or op == "MUL" and c != 1 or op == "XOR" and c:
                parts.append(UOp.const(bool(c) if dt == "bool" else c))
            if not parts:
                return UOp.const(bool(c) if dt == "bool" else c)
            y = parts[0]
            for t in parts[1:]:
                y = node(op,y,t)
            if y is not x and size(y) <= size(x):
                return y
        if algebra and op in ("ADD","MUL","SHL"):
            y = combine(x)
            if size(y) <= size(x) + (1 if algebra == 2 else 0):
                return y
        return x

    def run(start, inline, algebra):
        memo = {}
        budget = [3500]
        def rewrite(t, args):
            key = (t,args)
            if key in memo:
                return memo[key]
            budget[0] -= 1
            if budget[0] < 0:
                raise ValueError()
            if t.op == "PARAM" and args is not None:
                return args[t.arg[0]]
            if t.op == "CALL":
                actual = tuple(rewrite(v,args) for v in t.src[1:])
                if inline:
                    y = rewrite(t.src[0],actual)
                else:
                    body = rewrite(t.src[0],None)
                    y = UOp("CALL",(body,)+actual,t.arg)
            else:
                s = tuple(rewrite(v,args) for v in t.src)
                if t.op in ("ADD","MUL","MAX","XOR") and not t.shape:
                    y = node(t.op,*s)
                else:
                    y = t if s == t.src else UOp(t.op,s,t.arg)
            for _ in range(3):
                try:
                    z = simplify(y,algebra)
                except (ValueError, ArithmeticError, TypeError, IndexError):
                    break
                if z is y or z.dtype != y.dtype or z.shape != y.shape:
                    break
                y = z
            memo[key] = y
            return y
        return rewrite(start,None)

    def exhaustive(t):
        # Only use complete finite domains. No sampled equivalence tests.
        if t.dtype == "f32" or size(t) <= 2 or size(t) > 180:
            return t
        if any(v.op == "CALL" for v in t.toposort()):
            return t
        params = sorted(t.params, key=lambda p:p[0])
        if not params or len(params) > 4:
            return t
        slots, rows = [], [{}]
        for slot, typ, lo, hi in params:
            if typ == "bool":
                domain = (False,True)
            elif typ == "i32" and lo is not None and hi is not None and 0 < hi-lo+1 <= 64:
                domain = range(lo,hi+1)
            else:
                return t
            if slot in slots or len(rows)*len(domain) > 64:
                return t
            slots.append(slot)
            rows = [dict(list(row.items())+[(slot,v)]) for row in rows for v in domain]
        if len(rows)*size(t) > 3000:
            return t
        cast = bool if t.dtype == "bool" else int
        out = [cast(t.evaluate(row)) for row in rows]
        if all(v == out[0] for v in out):
            return UOp.const(out[0])
        found = t
        def consider(y):
            nonlocal found
            if y.dtype == t.dtype and size(y) < size(found):
                if all(cast(y.evaluate(row)) == v for row,v in zip(rows,out)):
                    found = y
        base = out[0]
        expr = const(base)
        variables = []
        for p in params:
            slot, typ, lo, hi = p
            a = UOp("PARAM",(),p)
            variables.append(a)
            consider(a)
            if typ != t.dtype:
                consider(UOp("CAST",(a,),t.dtype))
            if typ == "bool":
                if t.dtype == "bool":
                    consider(node("XOR",a,UOp.const(True)))
                a = UOp("CAST",(a,),"i32")
            start = rows[0][slot]
            for row,v in zip(rows,out):
                if row[slot] != start:
                    k = int(v)-int(out[0])
                    expr = plus(expr,scale(a,k))
                    base -= k*int(start)
                    break
            if t.dtype == "bool":
                for row,v in zip(rows,out):
                    if v != out[0] and row[slot] != start:
                        cut = row[slot]
                        consider(node("CMPLT",a,const(cut)) if out[0] else node("CMPLT",const(cut-1),a))
                        break
            elif len(set(out)) == 2:
                for row,w in zip(rows,out):
                    if w != out[0] and row[slot] != start:
                        consider(UOp("WHERE",(node("CMPLT",a,const(row[slot])),const(out[0]),const(w))))
                        break
        if t.dtype == "i32":
            consider(plus(expr,const(base-int(out[0]))))
        for a in variables:
            for b in variables:
                if a is b or a.dtype != b.dtype:
                    continue
                for op in (("MAX","XOR","CMPLT") if a.dtype == "bool" else ("MAX","XOR","CMPLT","ADD","MUL")):
                    consider(node(op,a,b))
        return found

    try:
        graph = list(root.toposort())
        calls = any(t.op == "CALL" for t in graph)
        for t in graph:
            rank(t)
        for inline in ((False,True) if calls else (False,)):
            current = root
            for level in (0,1,2,1):
                try:
                    y = run(current,inline,level)
                    if y.dtype == root.dtype and y.shape == root.shape and size(y) < size(best):
                        best = y
                    if y is current and level == 2:
                        break
                    current = y
                except Exception:
                    continue
        best = exhaustive(best)
    except Exception:
        return best
    return best
# END OPTIMIZER