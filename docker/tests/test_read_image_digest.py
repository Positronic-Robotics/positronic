import os
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / 'read_image_digest.sh'

# Serves the token, then one manifest status per call from `statuses`, in order. Each call that gets
# 200 gets a single-platform manifest of two layers.
FAKE_CURL = r"""#!/usr/bin/env bash
out= headers= url=
while [ $# -gt 0 ]; do
  case "$1" in
    -o) out=$2; shift 2 ;;
    -D) headers=$2; shift 2 ;;
    -w|-H) shift 2 ;;
    -*) shift ;;
    *) url=$1; shift ;;
  esac
done
case "$url" in
  *auth.docker.io*) echo '{"token": "t"}'; exit 0 ;;
esac
echo "$url" >> "$FAKE_DIR/manifest_calls"
calls=$(($(wc -l < "$FAKE_DIR/manifest_calls")))  # macOS wc pads the count with spaces
status=$(sed -n "${calls}p" "$FAKE_DIR/statuses")
printf 'HTTP/1.1 %s\r\ndocker-content-digest: sha256:abc\r\n' "$status" > "$headers"
echo '{"config": {"size": 10}, "layers": [{"size": 1000}, {"size": 2000}]}' > "$out"
printf %s "$status"
"""

FAKE_SLEEP = """#!/usr/bin/env bash
echo "$1" >> "$FAKE_DIR/sleeps"
"""


def _run(tmp_path: Path, statuses: list[int]) -> subprocess.CompletedProcess:
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    for name, text in {'curl': FAKE_CURL, 'sleep': FAKE_SLEEP}.items():
        (bin_dir / name).write_text(text)
        (bin_dir / name).chmod(0o755)
    (tmp_path / 'statuses').write_text(''.join(f'{s}\n' for s in statuses))
    env = {**os.environ, 'PATH': f'{bin_dir}:{os.environ["PATH"]}', 'FAKE_DIR': str(tmp_path)}
    return subprocess.run(['bash', str(SCRIPT), 'you/image:main'], env=env, capture_output=True, text=True)


def _lines(path: Path) -> list[str]:
    return path.read_text().splitlines() if path.exists() else []


def test_a_rate_limit_waits_and_reads_again(tmp_path):
    result = _run(tmp_path, [429, 200])
    assert result.returncode == 0, result.stderr
    assert 'digest            sha256:abc' in result.stdout
    assert 'compressed_bytes  3010' in result.stdout
    assert len(_lines(tmp_path / 'manifest_calls')) == 2
    assert len(_lines(tmp_path / 'sleeps')) == 1


def test_a_server_error_waits_and_reads_again(tmp_path):
    result = _run(tmp_path, [503, 200])
    assert result.returncode == 0, result.stderr
    assert len(_lines(tmp_path / 'sleeps')) == 1


def test_a_missing_image_fails_at_once(tmp_path):
    result = _run(tmp_path, [404])
    assert result.returncode == 1
    assert 'HTTP 404 for you/image:main: the image is not public, or the name is wrong' in result.stderr
    assert _lines(tmp_path / 'sleeps') == []


def test_a_rate_limit_that_does_not_clear_fails_with_its_cause(tmp_path):
    result = _run(tmp_path, [429] * 20)
    assert result.returncode == 1
    assert 'HTTP 429 for you/image:main: Docker Hub limits anonymous reads' in result.stderr
    calls = _lines(tmp_path / 'manifest_calls')
    assert len(calls) == len(_lines(tmp_path / 'sleeps')) + 1
