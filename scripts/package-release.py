"""Build the native compiler and smoke-test the unpacked OSIR distribution."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile


def output(*args, **kw):
    return subprocess.check_output(args, text=True, **kw).strip()


def require(value, message):
    if not value:
        raise SystemExit(message)


def licenses(packages, dest):
    for pkg in packages:
        if not pkg["source"]:
            continue
        d = dest / (pkg["name"] + "-" + pkg["version"])
        d.mkdir(parents=True)
        for f in Path(pkg["manifest_path"]).parent.iterdir():
            if f.is_file() and f.name.startswith(("LICENSE", "COPYRIGHT", "NOTICE")):
                shutil.copyfile(f, d / f.name)
        require(any(d.iterdir()), f"Check license for {pkg['name']}")
    rust = Path(output("rustc", "--print", "sysroot")) / "share/doc/rust"
    shutil.copyfile(rust / "COPYRIGHT-library.html", dest / "COPYRIGHT-library.html")
    shutil.copytree(rust / "licenses", dest / "licenses")


def main():
    os.chdir(Path(__file__).resolve().parents[1])
    require(not output("git", "status", "--porcelain"), "Build from a clean checkout")
    host = next(line.split()[1] for line in output("rustc", "-vV").splitlines() if line.startswith("host:"))
    version = json.loads(Path("osir.json").read_text())["version"]
    for p in Path("engine").rglob("osir.json"):
        require(json.loads(p.read_text())["version"] == version, f"Version mismatch in {p}")
    meta = json.loads(output("cargo", "metadata", "--locked", "--format-version", "1", "--filter-platform", host))
    for pkg in meta["packages"]:
        if pkg["id"] in meta["workspace_members"]:
            require(pkg["version"] == version, f"Version mismatch in {pkg['name']}")
    name = f"osir-{version}-{host}"
    dist = Path("build/dist").resolve()
    dist.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, RUSTFLAGS=f"--remap-path-prefix={Path.home()}=/osir-build")
    subprocess.run(["cargo", "build", "--release", "--locked", "-p", "osirc"], env=env, check=True)
    archive = dist / (name + ".tar.gz")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / name
        root.mkdir()
        sources = Path(tmp) / "sources.tar"
        subprocess.run(["git", "archive", "-o", sources, "HEAD"], check=True)
        subprocess.run(["tar", "-xf", sources, "-C", root], check=True)
        (root / "bin").mkdir()
        binary = root / "bin/osirc"
        shutil.copy2(Path(meta["target_directory"]) / "release/osirc", binary)
        require(str(Path.home()).encode() not in binary.read_bytes(), "Local path in binary")
        licenses(meta["packages"], root / "third-party")
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(root, arcname=name)
        check = Path(tmp) / "check"
        check.mkdir()
        subprocess.run(["tar", "-xzf", archive, "-C", check], check=True)
        cwd = check / name
        def run(*args):
            return output("bin/osirc", *args, cwd=cwd)
        require(run("--version").split()[1] == version, "Unexpected compiler version")
        run("verify", "examples/grammar_v1.osir")
        require(run("run", "--args=x=[7,8]", "examples/rolling_hash.osir") == "h = 1186", "Interpreter")
        program = "examples/observa/primos.osir"
        run("build-exe", program, "-o", "primes")
        require(output("./primes", "3000", cwd=cwd) == run("run", program, "--", "3000") == str(430).zfill(19), "Native code")
    print(archive)


if __name__ == "__main__":
    main()
