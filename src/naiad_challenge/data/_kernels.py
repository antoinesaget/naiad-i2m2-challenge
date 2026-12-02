"""Calculs compilés sur séries triées. Bornes [cible-lag-days, cible-lag[."""

import numpy as np
from numba import config, njit, prange, set_num_threads

EPS = 8 * np.finfo(np.float64).eps


def configure_threads(threads):
    # Respecter aussi une limite NUMBA_NUM_THREADS plus petite, fixée au démarrage.
    set_num_threads(min(threads, config.NUMBA_NUM_THREADS))


@njit(cache=True, parallel=True)
def prefixes(v, rq, starts, ends, q1, q2):
    s = np.empty(len(v))
    s1 = np.empty(len(v))
    n1 = np.empty(len(v), np.int32)
    n2 = np.empty(len(v), np.int32)
    nr = np.empty(len(v), np.int32)
    for g in prange(len(starts)):
        total = total1 = 0.0
        a = b = c = 0
        for i in range(starts[g], ends[g]):
            total += v[i]
            if rq[i] == q1:
                total1 += v[i]
                a += 1
            if rq[i] == q2:
                b += 1
            if rq[i] != 0:
                c += 1
            s[i] = total
            s1[i] = total1
            n1[i] = a
            n2[i] = b
            nr[i] = c
    return s, s1, n1, n2, nr


@njit(cache=True, parallel=True)
def pairs(gst, gch, event_ptr, pair_ptr):
    eids = np.empty(pair_ptr[-1], np.int32)
    chs = np.empty(pair_ptr[-1], np.int32)
    gids = np.empty(pair_ptr[-1], np.int32)
    for g in prange(len(gst)):
        for j, eid in enumerate(range(event_ptr[gst[g]], event_ptr[gst[g] + 1])):
            k = pair_ptr[g] + j
            eids[k] = eid
            chs[k] = gch[g]
            gids[k] = g
    return eids, chs, gids


@njit(cache=True, parallel=True)
def bounds(d, starts, ends, event_d, eids, gids, days, lag):
    lo = np.empty(len(eids), np.int32)
    hi = np.empty(len(eids), np.int32)
    for i in prange(len(eids)):
        g = gids[i]
        a = starts[g]
        b = ends[g]
        target = event_d[eids[i]] - lag
        lo[i] = a + np.searchsorted(d[a:b], target - days, side="left")
        hi[i] = a + np.searchsorted(d[a:b], target, side="left")
    return lo, hi


@njit(cache=True)
def difference(a, lo, hi, start):
    return a[hi - 1] - (a[lo - 1] if lo > start else 0)


@njit(cache=True, parallel=True)
def fill(
    v,
    d,
    rq,
    starts,
    event_d,
    eids,
    chs,
    gids,
    lo,
    hi,
    ps,
    ps1,
    pn1,
    pn2,
    pnr,
    mode,
    ops,
    q1,
    q2,
    nc,
    out,
    recency_days,
):
    use_prefix = mode == 0 and (
        len(ops) == 0 or (len(ops) == 1 and ops[0, 0] == 1 and ops[0, 1] == q1)
    )
    qualified = len(ops) == 1 and ops[0, 0] == 1
    for k in prange(len(eids)):
        left = lo[k]
        right = hi[k]
        if right <= left:
            continue
        eid = eids[k]
        ch = chs[k]
        gstart = starts[gids[k]]
        if use_prefix:
            n = difference(pn1, left, right, gstart) if qualified else right - left
            if n == 0:
                continue
            prefix = ps1 if qualified else ps
            total = difference(prefix, left, right, gstart)
            scale = abs(prefix[right - 1]) + (
                abs(prefix[left - 1]) if left > gstart else 0.0
            )
            if abs(total) < 1e-7 * scale:
                total = 0.0
                for i in range(left, right):
                    if not qualified or rq[i] == q1:
                        total += v[i]
            r = n if qualified else difference(pnr, left, right, gstart)
            c = 0 if qualified else difference(pn2, left, right, gstart)
            value = total / n
        else:
            n = right - left
            values = v[left:right].copy()
            remarks = rq[left:right].copy()
            dates = d[left:right].copy()
            for op in ops:
                kind = int(op[0])
                if kind == 2:
                    begin = max(0, n - int(op[1]))
                    size = n - begin
                    for j in range(size):
                        values[j] = values[begin + j]
                        remarks[j] = remarks[begin + j]
                        dates[j] = dates[begin + j]
                    n = size
                elif kind == 1:
                    size = 0
                    for j in range(n):
                        if remarks[j] == int(op[1]):
                            values[size] = values[j]
                            remarks[size] = remarks[j]
                            dates[size] = dates[j]
                            size += 1
                    n = size
                elif n >= int(op[3]):
                    ordered = np.sort(values[:n])
                    pos = (n - 1) * op[1]
                    j = int(pos)
                    low = ordered[j] + (ordered[min(j + 1, n - 1)] - ordered[j]) * (
                        pos - j
                    )
                    pos = (n - 1) * op[2]
                    j = int(pos)
                    high = ordered[j] + (ordered[min(j + 1, n - 1)] - ordered[j]) * (
                        pos - j
                    )
                    size = 0
                    for j in range(n):
                        if kind == 4 or (
                            values[j] >= low - EPS * abs(low)
                            and values[j] <= high + EPS * abs(high)
                        ):
                            values[size] = (
                                max(low, min(high, values[j]))
                                if kind == 4
                                else values[j]
                            )
                            remarks[size] = remarks[j]
                            dates[size] = dates[j]
                            size += 1
                    n = size
                if n == 0:
                    break
            if n == 0:
                continue
            r = c = 0
            total = weight = 0.0
            for j in range(n):
                if remarks[j] != 0:
                    r += 1
                if remarks[j] == q2:
                    c += 1
                if mode == 3:
                    # Facteur commun annulé : évite le sous-flux des fenêtres anciennes.
                    w = np.exp((dates[j] - dates[n - 1]) / recency_days)
                    weight += w
                    total += values[j] * w
                else:
                    total += values[j]
            if mode == 1:
                value = values[n - 1]
            elif mode == 2:
                value = np.median(values[:n])
            elif mode == 3:
                value = total / weight
            else:
                value = total / n
        out[eid, ch] = value
        out[eid, ch + nc] = np.log1p(n)
        out[eid, ch + 2 * nc] = c / r if r else np.nan


@njit(cache=True)
def is_ordered(ch, st, d, v, source_file, source_row, positions):
    for j in range(1, len(positions)):
        a = positions[j - 1]
        b = positions[j]
        left = (ch[a], st[a], d[a], v[a], source_file[a], source_row[a])
        right = (ch[b], st[b], d[b], v[b], source_file[b], source_row[b])
        if right < left:
            return False
    return True
