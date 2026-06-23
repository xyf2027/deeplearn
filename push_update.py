import os
import shutil
import subprocess
import sys

src = r"C:\Users\17715\Desktop\xyf"
dst = r"C:\Users\17715\Desktop\xyf_repo_clone"
git = r"C:\Program Files\Git\cmd\git.exe"
ssh = r"C:\Windows\System32\OpenSSH\ssh.exe"
key = r"C:\Users\17715\.ssh\id_ed25519_xyf"

env = os.environ.copy()
env["GIT_SSH_COMMAND"] = f'"{ssh}" -i "{key}" -o StrictHostKeyChecking=no'

print("Source directory:", src)
print("Clone directory:", dst)
print("Git executable:", git)
print("SSH key:", key)

if not os.path.isdir(src):
    print("Source directory does not exist:", src)
    sys.exit(1)

if os.path.isdir(dst):
    print("Removing existing clone:", dst)
    shutil.rmtree(dst)

print("Cloning remote repository...")
subprocess.check_call([git, "clone", "git@github.com:xyf2027/deeplearn.git", dst], env=env)

print("Clearing clone contents (preserving .git)...")
for entry in os.listdir(dst):
    if entry == ".git":
        continue
    path = os.path.join(dst, entry)
    if os.path.isdir(path):
        shutil.rmtree(path)
    else:
        os.remove(path)

print("Copying source files into clone...")
for entry in os.listdir(src):
    if entry == ".git":
        continue
    s = os.path.join(src, entry)
    d = os.path.join(dst, entry)
    if os.path.isdir(s):
        shutil.copytree(s, d)
    else:
        shutil.copy2(s, d)

print("Staging all changes...")
subprocess.check_call([git, "-C", dst, "add", "-A"], env=env)

status = subprocess.run([git, "-C", dst, "status", "--short"], env=env, capture_output=True, text=True)
print("Status output:\n" + status.stdout)
if not status.stdout.strip():
    print("No changes to commit. Exiting.")
    sys.exit(0)

print("Committing changes...")
subprocess.check_call([git, "-C", dst, "commit", "-m", "Update repository contents"], env=env)

print("Pushing to origin main...")
subprocess.check_call([git, "-C", dst, "push", "-u", "origin", "main"], env=env)

print("Push complete.")
