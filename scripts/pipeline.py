# SPDX-License-Identifier: MIT
"""Single, cross-platform entry point for running this project.

Every documented step is a subcommand here, so the same commands work on
Linux, macOS and Windows without a shell-specific wrapper:

    python scripts/pipeline.py setup      # create .venv and install requirements
    python scripts/pipeline.py data       # download the public ABIDE-I derivatives
    python scripts/pipeline.py features   # build the FC/BOLD cache used by the interface
    python scripts/pipeline.py demo       # train a federation trace the interface replays
    python scripts/pipeline.py test       # offline test suite
    python scripts/pipeline.py verify     # compliance, language, tests, data checks
    python scripts/pipeline.py serve      # start the API and interface
    python scripts/pipeline.py all        # data -> features -> demo -> test -> verify

The script never overwrites the recorded trace committed under
`runs/federation-demo-s42`; a new run always gets its own run id.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV = ROOT / '.venv'


def venv_python() -> Path:
    return VENV / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def python() -> Path:
    """Prefer the project environment, otherwise the interpreter running this script."""
    candidate = venv_python()
    if candidate.is_file() and candidate.resolve() != Path(sys.executable).resolve():
        return candidate
    return Path(sys.executable)


def display(part) -> str:
    """Show project files relative to the repository root in log output."""
    text = str(part)
    try:
        return str(Path(text).resolve().relative_to(ROOT))
    except (ValueError, OSError):
        return text


def run(steps, dry_run: bool = False) -> None:
    for label, command, cwd in steps:
        print(f'\n== {label}\n   $ {" ".join(display(part) for part in command)}', flush=True)
        if dry_run:
            continue
        started = time.perf_counter()
        completed = subprocess.run([str(part) for part in command], cwd=str(cwd or ROOT))
        if completed.returncode != 0:
            raise SystemExit(f'step failed ({completed.returncode}): {label}')
        print(f'   ok in {time.perf_counter() - started:.1f}s', flush=True)


def step(label, *command, cwd=None):
    return (label, tuple(command), cwd)


def cmd_setup(dry_run: bool, exact: bool = False) -> None:
    # Create the environment first, then install into it: resolving the interpreter before
    # the venv exists would install the dependencies into whatever Python invoked this script.
    if not venv_python().is_file():
        run([step('create virtual environment', Path(sys.executable), '-m', 'venv', VENV)], dry_run)
    lock = ROOT / 'requirements-lock.txt'
    requirements = lock if exact and lock.is_file() else ROOT / 'requirements.txt'
    print(f'\n== requirements file: {requirements.name}')
    run([step('install dependencies', python(), '-m', 'pip', 'install', '-r', requirements)], dry_run)
    print('\nEnvironment ready. Next: python scripts/pipeline.py data')


def cmd_data(dry_run: bool) -> None:
    run([step('download ABIDE-I derivatives', python(), '-m', 'fedbrain.runner', 'download')], dry_run)


def cmd_features(dry_run: bool) -> None:
    run([step('build health-data cache', python(), ROOT / 'scripts' / 'build_health_data.py')], dry_run)


def demo_config() -> Path:
    """Use the reused-selection config only when its reference checkpoint exists."""
    reference = ROOT / 'runs' / 'full-fedbrain-s42' / 'checkpoint.pt'
    name = 'federation_demo.json' if reference.is_file() else 'federation_demo_standalone.json'
    return ROOT / 'configs' / name


def cmd_demo(run_id: str, dry_run: bool, force: bool) -> None:
    target = ROOT / 'runs' / run_id
    if target.exists() and not force:
        print(f'run directory {target.relative_to(ROOT)} already exists; leaving it untouched.\n'
              f'Pass --run-id <new-name> or --force to train again.')
        return
    config = demo_config()
    print(f'configuration: {config.relative_to(ROOT)}')
    if config.name == 'federation_demo_standalone.json':
        print('note: runs/full-fedbrain-s42/checkpoint.pt is absent, so the sparse selection is\n'
              '      fitted by this run. The trace has the same structure as the committed one but\n'
              '      different numeric values.')
    run([step('train federation trace', python(), '-m', 'fedbrain.runner', 'train',
              '--config', config, '--run-id', run_id)], dry_run)
    print(f'\nTrace written to runs/{run_id}. Inspect it with: python scripts/pipeline.py serve')


def cmd_test(dry_run: bool) -> None:
    run([step('offline tests', python(), '-m', 'unittest', 'discover', '-s', 'tests', '-q')], dry_run)


def free_port() -> int:
    import socket
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        return probe.getsockname()[1]


def browser_available() -> bool:
    result = subprocess.run([str(python()), '-c', 'import playwright'], capture_output=True)
    return result.returncode == 0


def verify_health_views(dry_run: bool) -> None:
    """Start a temporary server, run the browser check against it, then stop it."""
    label = 'health views need no model checkpoint'
    port = free_port()
    base = f'http://127.0.0.1:{port}'
    command = (str(python()), str(ROOT / 'scripts' / 'check_health_independent.py'), base)
    print(f'\n== {label}\n   $ .venv python scripts/check_health_independent.py {base}', flush=True)
    if dry_run:
        return
    import urllib.error
    import urllib.request
    server = subprocess.Popen([str(python()), '-m', 'fedbrain.server', '--port', str(port)],
                              cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(60):
            if server.poll() is not None:
                raise SystemExit('temporary server exited before the browser check')
            try:
                with urllib.request.urlopen(f'{base}/api/health', timeout=2) as response:
                    if response.status == 200:
                        break
            except (urllib.error.URLError, OSError):
                time.sleep(1)
        else:
            raise SystemExit('temporary server did not become ready')
        completed = subprocess.run(list(command), cwd=str(ROOT))
        if completed.returncode != 0:
            raise SystemExit(f'step failed ({completed.returncode}): {label}')
    finally:
        server.terminate()
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait(timeout=10)


def cmd_verify(dry_run: bool) -> None:
    checks = [
        step('license and portability compliance', python(), ROOT / 'scripts' / 'check_compliance.py'),
        step('English-only repository', python(), ROOT / 'scripts' / 'check_no_chinese.py'),
        step('offline tests', python(), '-m', 'unittest', 'discover', '-s', 'tests', '-q'),
    ]
    run(checks, dry_run)
    if not (ROOT / 'data' / 'abide' / 'manifest.json').is_file():
        print('note: data/abide is absent, skipping the health-data independence check')
    elif not browser_available():
        print('note: playwright is not installed, skipping the health-data browser check')
    else:
        verify_health_views(dry_run)


def cmd_serve(port: int, dry_run: bool) -> None:
    """Replace this process with the server so Ctrl+C closes the listening socket.

    A child process would outlive an interrupted parent and keep the port bound.
    """
    interpreter = python()
    command = [str(interpreter), '-m', 'fedbrain.server', '--port', str(port)]
    print(f'\n== serve API and interface\n   $ {" ".join(display(part) for part in command)}\n'
          f'   http://127.0.0.1:{port}  (Ctrl+C stops it)', flush=True)
    if dry_run:
        return
    os.execv(str(interpreter), command)


def cmd_all(args) -> None:
    cmd_data(args.dry_run)
    cmd_features(args.dry_run)
    cmd_demo(args.run_id, args.dry_run, args.force)
    cmd_test(args.dry_run)
    cmd_verify(args.dry_run)
    print('\nAll pipeline steps finished. Start the interface with:\n'
          '    python scripts/pipeline.py serve')


def main() -> int:
    parser = argparse.ArgumentParser(
        description='Run the FedBrain six-site federated pipeline and its interface.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    parser.add_argument('--dry-run', action='store_true', help='print the commands without running them')
    subparsers = parser.add_subparsers(dest='command', required=True)

    for name, help_text in (
        ('setup', 'create the virtual environment and install dependencies'),
        ('data', 'download the public ABIDE-I derivatives'),
        ('features', 'build the FC/BOLD cache used by the health views'),
        ('demo', 'train a federation trace that the interface replays'),
        ('test', 'run the offline test suite'),
        ('verify', 'run compliance, language, test and data checks'),
        ('all', 'run data, features, demo, test and verify'),
    ):
        sub = subparsers.add_parser(name, help=help_text, description=help_text)
        if name in ('demo', 'all'):
            sub.add_argument('--run-id', default='demo-run',
                             help='run directory to write (default: demo-run)')
            sub.add_argument('--force', action='store_true', help='retrain even if the run directory exists')
        if name == 'setup':
            sub.add_argument('--exact', action='store_true',
                             help='install requirements-lock.txt (exact versions of the reference environment)')
    serve = subparsers.add_parser('serve', help='start the API and interface')
    serve.add_argument('--port', type=int, default=8765, help='port to listen on (default: 8765)')

    args = parser.parse_args()
    handlers = {
        'setup': lambda: cmd_setup(args.dry_run, getattr(args, 'exact', False)),
        'data': lambda: cmd_data(args.dry_run),
        'features': lambda: cmd_features(args.dry_run),
        'test': lambda: cmd_test(args.dry_run),
        'verify': lambda: cmd_verify(args.dry_run),
        'serve': lambda: cmd_serve(args.port, args.dry_run),
        'all': lambda: cmd_all(args),
    }
    if args.command == 'demo':
        cmd_demo(args.run_id, args.dry_run, args.force)
    else:
        handlers[args.command]()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
