"""Deterministic recovery failures; never contact a Spark or use live guard state."""
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
SCRIPT = SCRIPTS / 'deepseek-boot-guard.py'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


guard = load('guard', SCRIPT)
remote = load('remote', SCRIPTS / 'deepseek_recovery_node.py')


def reports(rebooted=()):
    result = {}
    for host, roles in guard.ROLES.items():
        ranks = {}
        for role in sorted(roles):
            failed = bool(rebooted) and (role == 'worker' or host in rebooted)
            ranks[role] = dict(id=host + role, state='exited' if failed else 'running',
                               health='unhealthy' if failed else 'healthy', exit_code=255 if failed else 0,
                               started='original', oom=False)
        lease = dict(owner=guard.OWNER, digest=guard.DIGEST, phase='started', runtime_identity=guard.RUNTIME,
                     gid_index=3, container_ids=[item['id'] for item in ranks.values()])
        result[host] = dict(boot_id=host + ('-new' if host in rebooted else '-old'), reservation=lease, ranks=ranks)
    return result


class Cluster:
    def __init__(self, rebooted=(), fail=None):
        self.reports = reports(rebooted)
        self.fail = fail
        self.starts = []
        self.calls = []
        self.plan = {'deployment': {'nodes': ['66f1', 'e8f1']}}
        self.gids = {'66f1': 3, 'e8f1': 4}

    def observe(self):
        if self.fail == 'observe':
            raise guard.GateError('unreachable')
        return copy.deepcopy(self.reports)

    def call(self, node, operation, expected, **kwargs):
        self.calls.append(operation)
        assert expected == self.reports[node]
        if operation == 'start':
            saved = json.loads((guard.STATE / 'state.json').read_text())
            assert saved['attempt']['phase'] == 'fenced'
            self.starts.append(node)
        if self.fail == operation:
            raise guard.GateError('injected failure')
        if operation == 'start':
            r = self.reports[node]
            for rank in r['ranks'].values():
                rank.update(state='running', health='healthy', exit_code=0)
            r['reservation']['gid_index'] = kwargs['gid']
            return r['reservation']
        if operation == 'admit':
            return self.gids[node]
        if operation == 'audit':
            return {'speech_idle': True}
        raise AssertionError(operation)

    def accept(self, receipt):
        self.calls.append('accept')
        if self.fail == 'accept':
            raise guard.GateError('gateway-failed')
        if self.fail == 'changed':
            self.reports['66f1']['boot_id'] = 'another'


class BootPolicyTests(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        for target, key, value in [(guard, 'STATE', root), (guard.subprocess, 'run', MagicMock())]:
            self.stack.enter_context(patch.object(target, key, value))
        self.stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.clock = self.stack.enter_context(patch.object(guard.time, 'time', return_value=100000))
        self.state = {'version': 1, 'armed': False}
        guard.check(self.state, Cluster(), arm=True)

    def test_healthy_and_paused_are_untouched(self):
        cluster = Cluster()
        guard.check(self.state, cluster)
        self.assertFalse(cluster.calls)
        guard.main(['pause'])
        state = json.loads((guard.STATE / 'state.json').read_text())
        guard.check(state, Cluster(['66f1'], fail='observe'))
        self.assertFalse(state['armed'])

    def test_same_boot_stop_cannot_restart_after_later_reboot(self):
        c = Cluster()
        c.reports['e8f1']['ranks']['worker']['state'] = 'exited'
        guard.check(self.state, c)
        self.assertFalse(self.state['armed'])
        other = Cluster(['66f1'])
        guard.check(self.state, other)
        self.assertFalse(other.calls)

    def test_no_takeover_of_healthy_cleanly_stopped_oom_or_changed_owner(self):
        for change in ('healthy', 'clean', 'oom', 'owner', 'sidecar', 'missing'):
            c = Cluster(['66f1'])
            r = c.reports['e8f1']
            if change == 'healthy':
                r['ranks']['worker']['state'] = 'running'
            if change == 'clean':
                r['ranks']['worker']['exit_code'] = 0
            if change == 'oom':
                r['ranks']['worker']['oom'] = True
            if change == 'owner':
                r['reservation']['owner'] = 'other'
            if change == 'sidecar':
                r['ranks']['vision']['id'] = 'replaced'
            if change == 'missing':
                r['reservation'] = None
            with self.subTest(change=change), self.assertRaises(guard.GateError):
                guard.check(self.state, c)
            self.assertFalse(c.calls)

    def test_single_or_dual_boot_requires_stable_pair_then_acceptance(self):
        for rebooted in (['66f1'], ['e8f1'], ['66f1', 'e8f1']):
            state = copy.deepcopy(self.state)
            c = Cluster(rebooted)
            guard.check(state, c)
            self.assertEqual(c.starts, [])
            self.clock.return_value += 60
            c.gids['66f1'] = 4
            guard.check(state, c)
            self.assertEqual(c.starts, [])
            self.clock.return_value += 60
            guard.check(state, c)
            self.assertEqual(c.starts, ['66f1', 'e8f1'])
            self.assertEqual(c.calls[-1], 'accept')
            self.assertEqual(state['baseline'], guard.epochs(c.reports))
            self.assertIsNone(state['attempt'])
            self.assertEqual(state['last_attempt']['phase'], 'accepted')
            guard.check(state, c)
            self.assertEqual(len(c.starts), 2)
            c.reports['66f1']['boot_id'] = 'reboot-again'
            guard.check(state, c)
            self.assertFalse(state['armed'])

    def test_unreachable_or_busy_never_starts(self):
        for fail in ('observe', 'admit'):
            c = Cluster(['66f1'], fail=fail)
            with self.assertRaises(guard.GateError):
                guard.check(self.state, c)
            self.assertFalse(c.starts)
            self.assertIsNone(self.state['attempt'])

    def test_fence_survives_crash_or_failure_and_another_boot(self):
        for fail in ('start', 'accept', 'changed'):
            state = copy.deepcopy(self.state)
            c = Cluster(['66f1'], fail=fail)
            guard.check(state, c)
            self.clock.return_value += 60
            with self.assertRaises(guard.GateError):
                guard.check(state, c)
            loaded = json.loads((guard.STATE / 'state.json').read_text())
            restarted = Cluster(['66f1', 'e8f1'])
            guard.check(loaded, restarted)
            self.assertTrue(loaded['attempt'])
            self.assertFalse(restarted.calls)
            self.assertEqual(loaded['baseline'], self.state['baseline'])

    def test_arm_requires_healthy_identity_and_real_acceptance(self):
        for c in (Cluster(['66f1']), Cluster(fail='accept'), Cluster(fail='audit')):
            state = {'armed': False}
            with self.assertRaises(guard.GateError):
                guard.check(state, c, arm=True)
            self.assertFalse(state['armed'])

    def test_source_drift_is_rejected(self):
        path = guard.STATE / 'source'
        path.write_bytes(b'changed')
        with self.assertRaises(guard.GateError):
            guard.verified(path, guard.PLAN_SHA)


class NodeTests(unittest.TestCase):
    def test_only_idle_matching_vision_can_survive_recovery(self):
        node = MagicMock()
        r = reports(['66f1'])['e8f1']
        checks = {'reservation': r['reservation'], 'gpu-idle': {'processes': [], 'containers': [{'id': 'e8f1vision'}]},
                  'vision-port': None, 'tensorfold-gid': 4, 'shared-memory': None}
        with patch.object(remote, 'runtime', return_value=4), patch.object(remote, 'speech_idle') as idle:
            for problem in (None, 'memory', 'speech', 'gpu', 'other-container', 'gid'):
                items = copy.deepcopy(checks)
                if problem == 'gpu':
                    items['gpu-idle']['processes'].append('321')
                if problem == 'other-container':
                    items['gpu-idle']['containers'].append({'id': 'other'})
                if problem == 'gid':
                    items['tensorfold-gid'] = 3
                idle.return_value = problem != 'speech'
                node.preflight.return_value = {'checks': [dict(check=k, details=v, passed=k == 'tensorfold-gid' or
                    (k == 'shared-memory' and problem != 'memory')) for k, v in items.items()]}
                request = {'node': {'hostname': 'spark-e8f1'}}
                if problem is None:
                    self.assertEqual(remote.admission(node, request, r), 4)
                else:
                    with self.subTest(problem=problem), self.assertRaises(RuntimeError):
                        remote.admission(node, request, r)

    def test_gid_replacement_uses_stopped_id_preserves_sidecar_and_fails_closed_on_race(self):
        for race in (False, True):
            node = MagicMock()
            before = reports(['66f1'])['e8f1']
            worker = {'container_name': 'exact', 'labels': {'io.spark.digest': guard.DIGEST}}
            request = {'owner': guard.OWNER, 'image_id': guard.IMAGE,
                       'compose': {'services': {'worker': worker}}}
            node.run.return_value = json.dumps([{'Id': 'new', 'State': {'Status': 'created'},
                                                 'Image': guard.IMAGE, 'Config': {'Labels': worker['labels']}}])
            with tempfile.TemporaryDirectory() as root, patch.object(remote.subprocess, 'run'), \
                    patch.object(remote, 'inspect', return_value=reports()['e8f1'] if race else before):
                node.STATE = Path(root)
                (node.STATE / guard.OWNER).mkdir()
                if race:
                    with self.assertRaises(RuntimeError):
                        remote.rebind(node, request, before, 4)
                else:
                    remote.rebind(node, request, before, 4)
                    saved = node.atomic.call_args.args[1]
                    self.assertEqual(set(saved['container_ids']), {'new', 'e8f1vision'})
                    self.assertEqual(saved['gid_index'], 4)
                removals = [c.args[0] for c in node.run.call_args_list if 'rm' in c.args[0]]
                self.assertEqual(removals, [] if race else [['docker', 'rm', 'e8f1worker']])

    def test_recovery_starts_only_exited_members_after_locked_recheck(self):
        for rebooted in (['66f1'], ['e8f1']):
            r = reports(rebooted)['e8f1']
            node = MagicMock()
            node.run.side_effect = lambda argv, **kw: 'healthy' if argv[:2] == ['docker', 'inspect'] else ''
            payload = dict(operation='start', request={'node': {'hostname': 'spark-e8f1'}}, expected=r, gid=3)
            with patch.object(remote, 'inspect', return_value=r), patch.object(remote, 'admission', return_value=3), \
                    patch.object(remote, 'speech_idle', return_value=True):
                remote.run(node, payload)
                starts = [call.args[0][-1] for call in node.run.call_args_list if call.args[0][:2] == ['docker', 'start']]
                self.assertEqual(starts, ['e8f1worker'] if rebooted == ['66f1'] else ['e8f1vision', 'e8f1worker'])
                payload['expected'] = reports()['e8f1']
                with self.assertRaises(RuntimeError):
                    remote.run(node, payload)


class LockTests(unittest.TestCase):
    def test_cross_process_lock_refuses_second_coordinator(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(guard, 'STATE', Path(directory)):
            code = ("import importlib.util,pathlib; "
                    f"s=importlib.util.spec_from_file_location('g',{str(SCRIPT)!r}); "
                    "g=importlib.util.module_from_spec(s); s.loader.exec_module(g); "
                    f"g.STATE=pathlib.Path({directory!r}); g.main(['status'])")
            with guard.locked():
                result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('coordinator-busy', result.stderr)
            with guard.locked():
                pass
