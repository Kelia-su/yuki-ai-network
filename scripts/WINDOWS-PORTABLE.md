# Yuki miner: Windows x64 local portable build

完整解压到较短的路径，双击 `Start.cmd`。首次使用可选 1 创建钱包，选 2
校验备份并查看公开地址，选 3 检查显卡。菜单每次执行一项，完成后重新打开即可。
钱包默认保存在 `%USERPROFILE%\YukiMiner\worker.yukibak`，请单独备份文件和口令。
选 4 可检查本地 JSON 配置，选 5 使用配置启动，选 6 手动输入协调器和钱包路径。
输入路径时可拖入文件。仅使用可信配置。LAN Token 应保存在私有文件中，
提示时输入文件路径。请勿在 URL 或配置中写入口令。实际接单需要获得协调器授权。

Extract the entire ZIP to a short path, e.g. `D:\YukiTest`. Open PowerShell
in the extracted `yuki-miner` directory. Keep `runtime` beside both launchers.
No pip, system Python, activation, downloads or administrator rights are needed.

```powershell
.\yuki-miner.cmd --help
.\yuki-wallet.cmd --help
.\runtime\python.exe -I -B -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

Offline one-step training smoke test, using the local license as sample text:

```powershell
$checkpoint = Join-Path $env:TEMP ('yuki-' + [guid]::NewGuid() + '.pt')
.\runtime\python.exe -I -B -X utf8 -m yuki.text_lm train --device cuda --corpus .\LICENSE --checkpoint $checkpoint --steps 1 --context 16 --n-layer 1 --n-head 2 --d-model 32 --d-ff 64 --batch 2
```

Use `--device cpu` for a local CPU check. CUDA requires a supported NVIDIA GPU
and a driver compatible with the packaged torch build (see `versions.txt`).
The normal text worker uses torch's CUDA libraries, not the optional canonical
`det_gemm` and `det_ops` kernels. Their sources are included, not compiled
extensions or a JIT toolchain. A CPU smoke test does not prove CUDA eligibility.

For a new test wallet, use `.\yuki-wallet.cmd --out D:\Private\worker.yukibak`
in a private location outside the extraction tree and follow the password prompts.
Back up the encrypted file and password separately. To check configuration only:

```powershell
.\yuki-wallet.cmd --verify D:\Private\worker.yukibak
.\yuki-miner.cmd --dry-run --url http://127.0.0.1:8000 --wallet D:\Private\worker.yukibak --workdir D:\Private\jobs
```

Dry-run checks public backup metadata, not the password. Actual mining needs an
authorized coordinator and connectivity. This is a local research build, not a release.

## Rebuild from the worktree

Use a standard Windows x64 CPython 3.12+ installation matching the project's
existing `.venv` exactly. The venv must already contain `packaging` and the
project's base and `train` dependencies installed from compatible wheels. Choose
a CUDA torch wheel for GPU training. Point `--crt` at the x64 Visual Studio
redistributable directory. From the repository root, e.g. on this build host:

```powershell
$python = 'D:\Program Files\Python313\python.exe'
$crt = 'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Redist\MSVC\14.44.35112\x64\Microsoft.VC143.CRT'
$output = 'D:\Yuki\portable-builds\yuki-win-x64-' + [guid]::NewGuid() + '.zip'
& $python -I -S -B scripts\build_windows_portable.py --crt $crt --check
& $python -I -S -B scripts\build_windows_portable.py --crt $crt --output $output
Get-FileHash -Algorithm SHA256 $output
```

Use `--venv PATH` for a different matching venv. No dependencies are installed.
The archive uses sorted paths and fixed timestamps. Reuse identical CPython,
CRT, wheel contents, compression runtime and working files for repeat builds.
The builder reads current `src/yuki` Python and CUDA sources, including local
edits, not a Git commit. Rebuild after concurrent edits settle. Only new ZIP
paths are accepted. Keep results outside release directories and review all
third-party redistribution terms before any distribution.