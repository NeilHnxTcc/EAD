from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote, urlsplit

import ead

ROOT = Path(__file__).resolve().parents[2]


def test_imports_resolve_inside_release():
    assert Path(ead.__file__).resolve().is_relative_to(ROOT)


def test_release_has_no_private_runtime_dependencies():
    patterns = [r'/Users/[^/]+/', r'/mnt/gemini[^\s"\']+', r'29\.22[56]\.\d+\.\d+',
                r'30\.77\.\d+\.\d+', r'cosine_ace_six_2026', r'from\s+suite\s+import']
    findings = []
    for path in (ROOT / 'ead').rglob('*'):
        if path.suffix not in ('.py', '.yaml', '.md', '.txt', '.json') or 'tests' in path.parts:
            continue
        text = path.read_text()
        findings.extend((str(path.relative_to(ROOT)), pattern) for pattern in patterns if re.search(pattern, text))
    assert findings == []


def test_verify_help_has_no_gpu_side_effects():
    result = subprocess.run([sys.executable, '-m', 'ead.scripts.verify', '--help'], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert '--model-size' in result.stdout


def test_release_documentation_local_links_resolve():
    documents = [ROOT / 'README.md', *(ROOT / 'ead').rglob('*.md')]
    broken = []
    for document in documents:
        for target in re.findall(r'!?\[[^\]]*\]\(([^)\s]+)\)', document.read_text()):
            url = urlsplit(target)
            if url.scheme or url.netloc or not url.path:
                continue
            if not (document.parent / unquote(url.path)).exists():
                broken.append((str(document.relative_to(ROOT)), target))
    assert broken == []
