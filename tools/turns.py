#!/usr/bin/env python3
"""Agent turns: the server answers, this script runs the bash calls and
sends the output back, at temperature 0 with reasoning off. Task db asks
four questions about a small duckdb database; task code finds, edits and
checks in a copy of five repo files (pinned at REV). No network; the
work directory shows as /work in tool output and its files have fixed
times, so runs match. A first request loads the model and is not shown.
Prints per turn prompt tokens, cached, new, first token s, predicted tokens,
tokens/s, tool s, wall s and the server's draft counts; then totals.
--record F saves the transcripts. --replay F sends the recorded requests
whatever the model answers, and marks each answer = or ! against the
recorded one, so two builds see the same inputs. --field K=JSON adds a
request field (again for more); other flags go to gall serve.

usage: python3 tools/turns.py GALL MODEL [--task db,code] [--turns 30]
         [--cap 4000] [--max 1024] [--record F | --replay F]
         [--field K=JSON]... [serve flags]"""
import argparse, json, os, re, socket, subprocess, sys, tempfile, threading
import time
from http.client import HTTPConnection
from pathlib import Path

R, REV = Path(__file__).resolve().parents[1], '6f9f371'
TOOLS = [{'type': 'function', 'function': {
    'name': 'bash', 'description': 'Run a shell command in the work'
    ' directory. Output is cut to its head and tail when long.',
    'parameters': {'type': 'object', 'required': ['command'],
                   'properties': {'command': {'type': 'string'}}}}}]
DB = '''set threads=1; select setseed(0.5);
create table customers as select i id, 'cust' || i name,
  ['UK','FR','DE','US','NL'][1 + (random() * 4.99)::int] country,
  if(random() < .1, null, date '2021-01-01' + (random() * 900)::int) joined
  from range(1, 301) t(i);
create table products as select i id,
  ['tea','coffee','cocoa','juice','water'][1 + i % 5] || ' ' || i name,
  ['drink','hot','cold'][1 + i % 3] category,
  round(1 + random() * 39, 2) price from range(1, 41) t(i);
create table orders as select i id, (1 + random() * 309)::int customer_id,
  date '2023-01-01' + (random() * 729)::int placed,
  ['card','cash','transfer',null][1 + (random() * 3.99)::int] payment
  from range(1, 2001) t(i);
create table items as select o.id order_id, (1 + random() * 39)::int
  product_id, if(random() < .03, null, 1 + (random() * 5)::int) qty
  from orders o, range(1 + o.id % 3);'''
FILES = {'alloc.rs': 'src/alloc.rs', 'runs.py': 'tools/runs.py',
         'cmp.py': 'tools/cmp.py', 'tokens.txt': 'tests/short/tokens.txt',
         'gen.txt': 'tests/short/gen.txt'}
TASKS = {
    'db': ('You are a data analyst. Use the bash tool. The database is'
           ' shop.duckdb in the work directory; query it with duckdb'
           ' -readonly shop.duckdb -c "SQL". Answer in one or two lines.', [
        'What tables does the database hold, with which columns?',
        'Which country had the most revenue (price times quantity) in 2024?',
        'Which three products sold the most units, and in what category?',
        'Check the data quality: orders without a known customer, items'
        ' without a quantity, and any other gaps you find.']),
    'code': ('You are a coding agent. Use the bash tool to read, search,'
             ' edit and run files in the work directory. Be brief.', [
        'Use grep to find which file decides when an allocation counts as'
        ' big. What is the size, in MiB?',
        'runs.py reports copy runs of 16, 32 and 64 tokens or more. Make it'
        ' report runs of 8+ too, then check it with: python3 runs.py'
        ' tokens.txt gen.txt',
        'Rename the function big to large in alloc.rs, with every use, then'
        ' show with grep that no call of big is left.'])}


def setup(task, d):
    d.mkdir()
    if task == 'db':
        subprocess.run(['duckdb', 'shop.duckdb'], input=DB, cwd=d, env=env(d),
                       text=True, capture_output=True, check=True)
    for f, p in FILES.items() if task == 'code' else ():
        Path(d, f).write_bytes(subprocess.run(
            ['git', 'show', f'{REV}:{p}'], cwd=R, capture_output=True,
            check=True).stdout)
    for f in [d.parent, d, *d.iterdir()]:
        os.utime(f, (1.7e9, 1.7e9))
    return str(d)


def env(d):
    return {'PATH': os.environ['PATH'], 'HOME': d, 'LC_ALL': 'C'}


def bash(cmd, d, cap):
    try:
        p = subprocess.run(['bash', '-c', cmd], cwd=d, env=env(d), text=True,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           timeout=60, errors='replace')
        o = p.stdout + (f'\n[exit {p.returncode}]' if p.returncode else '')
    except subprocess.TimeoutExpired:
        o = '[timed out after 60 s]'
    for x in (os.path.realpath(d), d):
        o = o.replace(x, '/work')
    h = cap // 2
    return o if len(o) <= cap else (
        f'{o[:h]}\n[... {len(o) - 2 * h} characters cut ...]\n{o[-h:]}')


def ask(port, msgs, a, log):
    q = {'model': 'inkling-2-mini', 'messages': msgs, 'tools': TOOLS,
         'temperature': 0, 'reasoning_effort': 'none', 'max_tokens': a.max,
         'stream': True, 'stream_options': {'include_usage': True}}
    for f in a.field:
        k, v = f.split('=', 1)
        q[k] = json.loads(v)
    n, t0, text, calls, u, t = len(log), time.monotonic(), '', [], {}, {}
    h = HTTPConnection('127.0.0.1', port, timeout=3600)
    h.request('POST', '/v1/chat/completions', json.dumps(q))
    for l in h.getresponse():
        if l.startswith(b'data: {'):
            e = json.loads(l[6:])
            u, t = e.get('usage', u), e.get('timings', t)
            for d in (c['delta'] for c in e['choices']):
                text += d.get('content') or ''
                calls += d.get('tool_calls', [])
    wall = time.monotonic() - t0
    while not any('gall: prompt' in l for l in log[n:]):
        time.sleep(0.01)
    l = [l for l in log[n:] if 'gall: prompt' in l][-1]
    m = {'role': 'assistant', 'content': text}
    return dict(m, tool_calls=calls) if calls else m, wall, [
        u['prompt_tokens'], t['cache_n'], t['prompt_n'],
        round(t['prompt_ms'] / 1e3, 2), t['predicted_n'],
        round(t['predicted_per_second'], 1)], re.sub(
        r'.*t/s,? ?', '', l.strip()) + ' ' + re.search(r'snap \d+', l)[0]


def key(m):
    f = [c['function'] for c in m.get('tool_calls', [])]
    return m.get('content', ''), [(c['name'], c['arguments']) for c in f]


def run(port, a, log):
    old = json.load(open(a.replay)) if a.replay else None
    out, rows = [], []
    for rec in old or [None for _ in a.task.split(',')]:
        task = rec['task'] if rec else a.task.split(',')[len(out)]
        sysm, qs = TASKS[task][0], list(TASKS[task][1])
        msgs = rec['messages'] if rec else [{'role': 'system',
                                             'content': sysm}]
        turns = rec['turns'] if rec else []
        with tempfile.TemporaryDirectory() as d:
            d = setup(task, Path(d, 'work'))
            for i in range(len(turns) if rec else a.turns):
                if rec:
                    m, wall, r, dr = ask(port, msgs[:turns[i]], a, log)
                    ts, ok = 0, '=' if key(m) == key(msgs[turns[i]]) else '!'
                else:
                    if msgs[-1]['role'] in ('system', 'assistant'):
                        if not qs:
                            break
                        msgs.append({'role': 'user', 'content': qs.pop(0)})
                    turns.append(len(msgs))
                    m, wall, r, dr = ask(port, msgs, a, log)
                    msgs.append(m)
                    t, ok = time.monotonic(), ''
                    msgs += [{'role': 'tool', 'tool_call_id': c['id'],
                              'content': bash(json.loads(c['function']
                              ['arguments']).get('command', ''), d, a.cap)}
                             for c in m.get('tool_calls', [])]
                    ts = time.monotonic() - t
                rows.append((wall, ts, r[4]))
                print(task, i + 1, *r, round(ts, 2), round(wall + ts, 2), ok,
                      dr, flush=True)
        out.append({'task': task, 'messages': msgs, 'turns': turns})
    w = sum(r[0] + r[1] for r in rows)
    print(f'{len(rows)} turns, {w:.1f} s, {w / len(rows):.2f} s a turn,'
          f' {sum(r[0] for r in rows) / len(rows):.2f} s model,'
          f' {sum(r[2] for r in rows)} tokens out')
    if a.record:
        json.dump(out, open(a.record, 'w'), indent=1)


def main():
    p = argparse.ArgumentParser(usage=__doc__, allow_abbrev=False)
    p.add_argument('gall'), p.add_argument('model')
    p.add_argument('--task', default='db,code')
    p.add_argument('--turns', type=int, default=30)
    p.add_argument('--cap', type=int, default=4000)
    p.add_argument('--max', type=int, default=1024)
    p.add_argument('--record'), p.add_argument('--replay')
    p.add_argument('--field', action='append', default=[])
    a, flags = p.parse_known_args()
    with tempfile.TemporaryDirectory() as home, socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
        s.close()
        sp = subprocess.Popen([a.gall, 'serve', a.model, '--port', str(port),
                               *flags], env=dict(os.environ, HOME=home),
                              stderr=subprocess.PIPE, text=True)
        log = []
        threading.Thread(target=lambda: log.extend(sp.stderr),
                         daemon=True).start()
        try:
            while socket.socket().connect_ex(('127.0.0.1', port)):
                time.sleep(0.05)
            ask(port, [{'role': 'user', 'content': 'Hi'}], a, log)
            print('task turn prompt cached new first_s gen t/s tool_s wall_s'
                  ' same server')
            run(port, a, log)
        finally:
            sp.terminate()
            sp.wait()


if __name__ == '__main__':
    main() if len(sys.argv) > 2 else sys.exit(__doc__)
