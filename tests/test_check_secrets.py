"""敏感信息扫描的隔离仓库回归测试。"""

import pathlib
import shutil
import subprocess
import tempfile
import unittest


SCANNER = pathlib.Path(__file__).resolve().parents[1] / "QingTian/scripts/check-secrets.sh"
BASH = shutil.which("bash")
if pathlib.Path(r"C:\Program Files\Git\bin\bash.exe").is_file():
    BASH = r"C:\Program Files\Git\bin\bash.exe"


@unittest.skipUnless(BASH and shutil.which("git"), "需要 Bash 与 Git")
class TestSecretScan(unittest.TestCase):
    """验证测试路径、行内注释及翻译文件不会屏蔽真实命中。"""

    def test_sensitive_values_and_translation(self):
        """伪造的密钥应被拦截，普通翻译应通过。"""
        password = "pass" + "word"
        cases = [
            ("tests/check.env", password + "=AbCdEf9876 # test\n", 1),
            ("src/test/key.txt", "-----BEGIN " + "RSA PRIVATE KEY----- # test\n", 1),
            ("web/i18n/locales/example.js", password + ": 'R4nd0mZ9',\n", 1),
            ("web/i18n/locales/example.js", password + ": 'Password',\n", 0),
            ("src/test/aws.txt", "AK" + "IA" + "QWERTYUIOPASDFGH # test\n", 1),
        ]
        with tempfile.TemporaryDirectory(prefix="cuda_ci_scan_") as temp:
            subprocess.run(["git", "init", "-q", temp], check=True)
            for name, data, expected in cases:
                with self.subTest(name=name, expected=expected):
                    path = pathlib.Path(temp, name)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(data, encoding="utf-8")
                    subprocess.run(["git", "-C", temp, "add", "--", name], check=True,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    result = subprocess.run([BASH, str(SCANNER), "--all"], cwd=temp,
                                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    self.assertEqual(result.returncode, expected)
                    subprocess.run(["git", "-C", temp, "rm", "--cached", "-q", "--", name], check=True)
                    path.unlink()


if __name__ == "__main__":
    unittest.main()
