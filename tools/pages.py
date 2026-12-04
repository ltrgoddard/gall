#!/usr/bin/env python3
"""Recall from tool output read as text and as page images (src/page.rs).
Four tool results in DIR (a duckdb table, ls -l and a Rust file, made by
the commands below, and D.txt, a `cargo build -v` log with one warning,
which you supply) and 24 questions with exact answers, at
temperature 0 with reasoning off. For each SPEC (or "text") prints the
prompt rows, the score and each miss. "paste:SPEC" puts the output in the
user message with the question; "whole:SPEC" asks 20 short tasks as text
and as a page and compares the answers.

usage: python3 tools/pages.py GALL MODEL DIR SPEC... (DIR: the material)"""
import json, os, re, socket, subprocess, sys, tempfile, threading, time
from http.client import HTTPConnection
from pathlib import Path

SQL = """create table t as select range id,
 (100000000000 + hash(range) % 899999999999)::bigint account,
 md5('x' || range)[:16] sha,
 ['net_rx_bytes', 'disk_io_wait', 'cpu_user_ms', 'mem_rss_kb',
  'gc_pause_us'][1 + range % 5] || '_' || (range * 37 % 100) metric,
 '/var/log/svc' || range % 4 || '/node_' || range * 13 % 97 || '.log' path,
 round(range * 7919 % 1000003 / 100, 2) val from range(1, 31); from t"""


def material(d):
    d = Path(d)
    if not (d / 'A.txt').exists():
        a = subprocess.run(['duckdb', '-no-agent', '-c', SQL],
                           capture_output=True, text=True).stdout
        (d / 'A.txt').write_text(a)
        b = subprocess.run('ls -l /usr/bin | sed -n 2,41p', shell=True,
                           capture_output=True, text=True).stdout
        (d / 'B.txt').write_text(b)
        r = Path(__file__).resolve().parents[1] / 'src/snap.rs'
        (d / 'C.txt').write_text(''.join(r.open().readlines()[:80]))
    return [(n, c, (d / f'{n}.txt').read_text()) for n, c in [
        ('A', "duckdb -c 'from t'"), ('B', 'ls -l /usr/bin | head -40'),
        ('C', 'head -80 src/snap.rs'), ('D', 'cargo build -v')]]


def questions(name, t):
    q = []
    if name == 'A':
        rows = [[c.strip() for c in l.split('│')[1:-1]]
                for l in t.splitlines() if l.startswith('│')][2:]
        cols = ['account', 'sha', 'metric', 'path', 'val']
        for i, r in enumerate(rows[1:30:4]):
            c = cols[i % 5]
            q.append((f'In the table, what is the {c} of the row with id '
                      f'{r[0]}? Reply with the value only.', r[1 + i % 5]))
    elif name == 'B':
        ls = [l.split() for l in t.splitlines() if " -> " not in l]
        for i, l in enumerate(ls[3:36:6]):
            q.append((f'What is the size in bytes of {l[-1]} in the listing?'
                      ' Reply with the number only.', l[4]) if i % 2 else
                     (f'Which file comes right after {l[-1]} in the '
                      'listing? Reply with its name only.',
                      ls[ls.index(l) + 1][-1]))
    elif name == 'C':
        ls = [l.strip() for l in t.splitlines() if len(l.strip()) > 40]
        for l in ls[2::len(ls) // 6][:6]:
            k = re.findall(r'[a-z_]{5,}', l)[0]
            q.append((f'Quote exactly the first line that contains '
                      f'`{k}`. Reply with the line only.',
                      next(x.strip() for x in t.splitlines() if k in x)))
    else:
        q = [(f'What is the value of {k} in the rustc command? Reply with '
              'the value only.', re.search(k + r'=(\S+)', t)[1])
             for k in ['-C metadata', '-C extra-filename']]
        q.append(('At which file, line and column is the warning? Reply as '
                  'file:line:column.', re.search(r'--> (\S+)', t)[1]))
        q.append(('What is the timestamp of the last build, in seconds, as '
                  'printed? Reply with the number only.',
                  re.search(r'last build at ([\d.]+)', t)[1]))
    return q


def pages(t, spec):
    s = spec.split(',')
    c, n = int(s[3]), int(s[4])
    ls = []
    for l in t.rstrip().split('\n'):
        l = l.rstrip().expandtabs(8)
        ls += [l[i:i + c] for i in range(0, len(l), c)] or ['']
    return [f'text:{spec}\n' + '\n'.join(ls[i:i + n])
            for i in range(0, len(ls), n)]


def ok(a, e):
    a = a.strip().strip('`').strip()
    return a == e or any(l.strip().strip('`').strip() == e
                         for l in a.splitlines()) or a.rstrip('.') == e


def ask(port, msgs, n=200):
    q = {'model': 'm', 'messages': msgs, 'temperature': 0, 'max_tokens': n,
         'reasoning_effort': 'none'}
    h = HTTPConnection('127.0.0.1', port, timeout=3600)
    t = time.time()
    h.request('POST', '/v1/chat/completions', json.dumps(q))
    r = json.loads(h.getresponse().read())
    if 'choices' not in r:
        sys.exit(r)
    return r, time.time() - t


def parts(body, spec):
    return [{'type': 'text', 'text': body}] if spec == 'text' else [
        {'type': 'image_url', 'image_url': {'url': u}}
        for u in pages(body, spec)]


# spec "paste:SPEC": the output pasted in the user message with the question
def turn(cmd, body, spec, qu):
    if spec.startswith('paste:'):
        return [{'role': 'user', 'content': [
            {'type': 'text', 'text': f'This is the output of `{cmd}`:'},
            *parts(body, spec[6:]), {'type': 'text', 'text': qu}]}]
    return [{'role': 'user', 'content': f'Run `{cmd}` and show me.'},
            {'role': 'assistant', 'content': '', 'tool_calls': [
                {'id': 'c1', 'type': 'function', 'function': {
                    'name': 'bash', 'arguments': json.dumps({'command': cmd})}}]},
            {'role': 'tool', 'tool_call_id': 'c1',
             'content': parts(body, spec)},
            {'role': 'user', 'content': qu}]


TASKS = [
    ('Reply with the third word of: amber falcon quietly drifts east',
     'quietly'),
    ('Write the word "lantern" backwards. Reply with that word only.',
     'nretnal'),
    ('What is 17 + 26 + 8? Reply with the number only.', '51'),
    ('Which is larger, 3417 or 3471? Reply with the number only.', '3471'),
    ('Reply in uppercase only: copper kettle', 'COPPER KETTLE'),
    ('Count the letters in "parallel". Reply with the number only.', '8'),
    ('Reply with the JSON object {"id": N} where N is 40 + 2, and nothing '
     'else.', '{"id": 42}'),
    ('Sort these words alphabetically, comma-separated: pear, apple, fig',
     'apple, fig, pear'),
    ('Give the file extension of /srv/app/build/main.tar.gz. Reply with it '
     'only, without the leading dot.', 'gz'),
    ('Reply with the last digit of 9137462.', '2'),
    ('Translate "good morning" into French. Reply with the translation '
     'only, in lowercase, without punctuation.', 'bonjour'),
    ('Reply with the snake_case form of "Total Row Count".',
     'total_row_count'),
    ('Reply with "yes" if 91 is prime, else "no".', 'no'),
    ('Repeat exactly: x7Q-k2z_9', 'x7Q-k2z_9'),
    ('What is the capital of Canada? Reply with one word.', 'Ottawa'),
    ('Reply with the number of words in: the quick brown fox jumps', '5'),
    ('Write the shell command that lists the files in /tmp. Reply with the '
     'command only.', 'ls /tmp'),
    ('Reply with the maximum of 12, 7, 31, 4.', '31'),
    ('Reply with the hex value of decimal 255, in lowercase, without 0x.',
     'ff'),
    ('Reply with the first and last letters of "orchestra", joined.', 'oa')]


def whole(port, spec):
    good, same, diff = [0, 0], 0, []
    for qu, e in TASKS:
        a = []
        for i, s in enumerate(['text', spec]):
            m = [{'role': 'user', 'content': parts(qu, s)}]
            a.append(ask(port, m, 60)[0]['choices'][0]['message']['content']
                     .strip())
            good[i] += ok(a[i], e)
        same += a[0] == a[1]
        if a[0] != a[1]:
            diff.append(f'{e!r}: text {a[0][:60]!r}, image {a[1][:60]!r}')
    print(f'whole:{spec}: right {good[0]} as text, {good[1]} as a page, '
          f'{same} of 20 the same', flush=True)
    for x in diff:
        print('  ', x, flush=True)


def serve(gall, model, f):
    home = tempfile.mkdtemp()
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
    p = subprocess.Popen([gall, 'serve', model, '--port', str(port)],
                         env=dict(os.environ, HOME=home),
                         stderr=subprocess.PIPE, text=True)
    log = []
    threading.Thread(target=lambda: log.extend(p.stderr), daemon=True).start()
    while socket.socket().connect_ex(('127.0.0.1', port)):
        time.sleep(0.05)
    try:
        f(port)
    finally:
        p.terminate()
        p.wait()


def main(gall, model, d, *specs):
    mat = material(d)
    def run(port):
        for spec in specs:
            if spec.startswith('whole:'):
                whole(port, spec[6:])
                continue
            good, rows, miss = 0, 0, []
            for name, cmd, body in mat:
                rows += ask(port, turn(cmd, body, spec, ''), 1)[0][
                    'usage']['prompt_tokens']
                for qu, e in questions(name, body):
                    r, _ = ask(port, turn(cmd, body, spec, qu))
                    a = r['choices'][0]['message']['content']
                    good += ok(a, e)
                    if not ok(a, e):
                        miss.append(f'{name} {e!r} -> {a.strip()[:120]!r}')
            print(f'{spec}: {rows} prompt rows, {good} of 24', flush=True)
            for x in miss:
                print('  ', x, flush=True)
    serve(gall, model, run)


if __name__ == '__main__':
    main(*sys.argv[1:]) if len(sys.argv) > 4 else sys.exit(__doc__)
