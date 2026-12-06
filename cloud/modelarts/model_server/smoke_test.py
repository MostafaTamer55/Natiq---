"""
smoke_test.py - اختبار سريع لسيرفر الـ inference قبل ما يطلع على الكلاود.

    python smoke_test.py                       # السيرفر المحلي http://127.0.0.1:8080
    python smoke_test.py http://<ECS-or-ModelArts-URL>

بيتأكد من: /health ، طلب حرف (42 رقم)، طلب تحكم (84 رقم)، رفض عدد غلط، وزمن الطلب.
"""
import sys, time, json, urllib.request, urllib.error

BASE = (sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:8080').rstrip('/')


def call(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data=data, headers={'Content-Type': 'application/json'})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read()), (time.perf_counter() - t0) * 1000
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(), (time.perf_counter() - t0) * 1000


ok = True
def check(name, cond, info):
    global ok
    ok &= bool(cond)
    print(('PASS ' if cond else 'FAIL ') + name, info)

s, b, ms = call('/health');                                         check('health', s == 200, b)
s, b, ms = call('/', {'type': 'letter', 'features': [0.0] * 42});   check('letter', s == 200 and 'label' in b, f'{b} {ms:.1f} ms')
s, b, ms = call('/', {'type': 'control', 'features': [0.0] * 84});  check('control', s == 200 and 'label' in b, f'{b} {ms:.1f} ms')
s, b, ms = call('/', {'type': 'letter', 'features': [0.0] * 10});   check('bad length -> 400', s == 400, s)

times = [call('/', {'type': 'letter', 'features': [0.1] * 42})[2] for _ in range(50)]
times.sort()
print(f'50 letter requests: median {times[25]:.1f} ms | p95 {times[47]:.1f} ms (includes network)')
sys.exit(0 if ok else 1)
