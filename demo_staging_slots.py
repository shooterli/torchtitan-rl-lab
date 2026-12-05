"""Independent CPU timing example for reusable H2D/compute/D2H staging slots.

Durations are virtual; engines are independent, callbacks cost zero, and no
collective, tensor allocation, device stream, or optimizer runs here.
"""


def pipeline(jobs=4, slots=2, h2d=2, compute=3, d2h=1):
    if min(jobs, slots) < 1 or min(h2d, compute, d2h) < 0:
        raise ValueError("positive counts and nonnegative durations required")
    h_free = c_free = d_free = 0
    slot_free = [0] * slots
    rows = []
    for index in range(jobs):
        slot = index % slots
        h_start = max(h_free, slot_free[slot])
        h_free = h_start + h2d
        c_start = max(c_free, h_free)
        c_free = c_start + compute
        d_start = max(d_free, c_free)
        d_free = d_start + d2h
        slot_free[slot] = d_free
        rows.append(dict(job=index, slot=slot, h_start=h_start, h_end=h_free,
                         c_start=c_start, c_end=c_free, d_start=d_start, d_end=d_free))
    return rows


def main():
    for jobs in (1, 4, 8):
        for slots in (1, 2):
            rows = pipeline(jobs, slots)
            assert rows[-1]["d_end"] <= jobs * 6
            if slots == 1:
                assert rows[-1]["d_end"] == jobs * 6
            for index, row in enumerate(rows):
                assert row["c_start"] >= row["h_end"]
                assert row["d_start"] >= row["c_end"]
                if index >= slots:
                    assert row["h_start"] >= rows[index - slots]["d_end"]
                if index:
                    for stage in ("h", "c", "d"):
                        assert row[stage + "_start"] >= rows[index - 1][stage + "_end"]
    rows = pipeline()
    assert [(r["h_start"], r["c_start"], r["d_end"]) for r in rows] == [
        (0, 2, 6), (2, 5, 9), (6, 8, 12), (9, 11, 15)]
    for row in rows:
        print(f"job {row['job']}, slot {row['slot']}: "
              f"H2D {row['h_start']}-{row['h_end']}, "
              f"compute {row['c_start']}-{row['c_end']}, "
              f"D2H {row['d_start']}-{row['d_end']}")
    print("PASS: single-slot 24, two-slot 15 virtual seconds; six resource/lifetime cases.")


if __name__ == "__main__":
    main()
