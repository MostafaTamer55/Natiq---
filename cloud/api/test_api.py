"""python test_api.py http://127.0.0.1:8000 <NATIQ_CLIENT_KEY>"""
import sys, json, urllib.request, urllib.error

BASE, KEY = sys.argv[1].rstrip('/'), sys.argv[2]


def call(path, body=None, key=None):
    headers = {'Content-Type': 'application/json'}
    if key:
        headers['X-Natiq-Key'] = key
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


ok = True
def check(name, cond, info):
    global ok
    ok &= bool(cond)
    print(('PASS ' if cond else 'FAIL ') + name, info)

L = {'type': 'letter', 'features': [0.0] * 42}
s, b = call('/health');                                         check('health', s == 200, b)
s, b = call('/predict', L);                                     check('no key -> 401', s == 401, s)
s, b = call('/predict', L, 'wrong');                            check('wrong key -> 401', s == 401, s)
s, b = call('/predict', L, KEY);                                check('letter', s == 200 and 'label' in b, b)
s, b = call('/predict', {'type': 'control', 'features': [0.0] * 84}, KEY); check('control', s == 200 and 'label' in b, b)
s, b = call('/predict', {'type': 'letter', 'features': [0.0] * 10}, KEY);  check('bad length -> 400', s == 400, s)
s, b = call('/predict', {'type': 'xyz', 'features': [0.0]}, KEY);          check('bad type -> 400', s == 400, s)
sys.exit(0 if ok else 1)
