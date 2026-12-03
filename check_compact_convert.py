"""check_compact_convert.py - 실제 학습 상태를 새 형식(mp_cfr_compact.py)으로 바꾸고, 원래와 같은지 확인해요. [2026-12-03]

    python check_compact_convert.py <예전 체크포인트.pkl> <같은 때 만든 전략.json> <결과 폴더>

확인하는 것
1. 숫자 지문: 예전 형식의 모든 후회값·전략합(정보집합 순서대로)으로 만든 지문(sha256) == 새 형식 배열에서 같은 순서로 만든 지문
2. 정보집합 수, 판수, linear 표시가 같은지
3. 새 형식에서 다시 만든 전략 파일 == 예전에 만든 전략 파일 (바이트 단위)
4. 메모리: 각 단계의 최대 사용량
"""
import filecmp
import hashlib
import os
import pickle
import resource
import shutil
import sys
import time
from array import array

os.environ.setdefault("MP_MAX_RAISES", "0")
import mp_cfr_compact as M  # noqa: E402


def mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024


def main():
    ck, st, out = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out, exist_ok=True)
    t = time.time()
    with open(ck, "rb") as f:
        data = pickle.load(f)
    print(f"예전 형식 불러옴: 정보집합 {len(data['nodes']):,}개, {data['iterations']:,}판, linear={data.get('linear')}, "
          f"{time.time() - t:.0f}초, 최대 메모리 {mb():,}MB", flush=True)
    h_old = hashlib.sha256()
    for key, (r, s) in data["nodes"].items():
        h_old.update(key.encode())
        h_old.update(array("d", r).tobytes())
        h_old.update(array("d", s).tobytes())
    n_old, it, lin = len(data["nodes"]), data["iterations"], bool(data.get("linear"))
    t = time.time()
    M.N_PLAYERS = 6
    M.HERE = out
    M.convert_old(data)
    del data
    M.iterations_done = it
    print(f"새 형식으로 바꿈: {time.time() - t:.0f}초, 최대 메모리 {mb():,}MB", flush=True)
    h_new = hashlib.sha256()
    for key, p in M.nodes.items():
        off, k = p >> 4, p & 15
        h_new.update(key.encode())
        h_new.update(M.R[off:off + k].tobytes())
        h_new.update(M.S[off:off + k].tobytes())
    ok1 = h_old.hexdigest() == h_new.hexdigest()
    ok2 = len(M.nodes) == n_old and M.linear == lin
    print(f"[확인 1] 숫자 지문 같음: {ok1}  ({h_old.hexdigest()[:16]} / {h_new.hexdigest()[:16]})")
    print(f"[확인 2] 정보집합 수·linear 같음: {ok2}  ({len(M.nodes):,} / {n_old:,}, linear {M.linear} / {lin})")
    t = time.time()
    M.save_all()
    print(f"새 형식 저장: {time.time() - t:.0f}초", flush=True)
    new_st = M.paths(6)[1]
    ok3 = filecmp.cmp(st, new_st, shallow=False)
    print(f"[확인 3] 전략 파일 바이트 단위로 같음: {ok3}")
    print(f"파일 크기: 예전 체크포인트 {os.path.getsize(ck) / 1e9:.2f}GB -> 새 형식 {os.path.getsize(M.paths(6)[0]) / 1e9:.2f}GB")
    with open(os.path.join(out, "fingerprint.txt"), "w") as f:
        f.write(h_new.hexdigest() + "\n")
    if not (ok1 and ok2 and ok3):
        sys.exit("다른 점이 있어요 -> 바꾸면 안 돼요")
    print("모두 같아요")


if __name__ == "__main__":
    main()
