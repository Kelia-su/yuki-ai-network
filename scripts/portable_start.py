"""Interactive entry point for the Windows portable miner."""
from pathlib import Path


def ask_path(label: str, default: Path | None = None) -> str:
    hint = f" [{default}]" if default else ""
    value = input(f"{label}{hint}：").strip().strip('"')
    if not value and default is None:
        raise ValueError("路径不能为空")
    return value or str(default)


def main() -> int:
    print("Yuki AI Network | Windows x64\n")
    print("1  创建加密钱包\n2  校验钱包并查看地址\n3  检查显卡")
    print("4  检查矿工配置\n5  使用配置启动矿工\n6  手动填写参数并启动\n0  退出")
    choice = input("请选择：").strip()
    home = Path.home() / "YukiMiner"
    if choice == "0":
        return 0
    if choice in {"1", "2"}:
        from yuki import miner_wallet

        backup = ask_path("钱包路径", home / "worker.yukibak")
        return miner_wallet.main(["--out" if choice == "1" else "--verify", backup])
    if choice == "3":
        import torch

        print(f"PyTorch {torch.__version__} | CUDA {torch.version.cuda}")
        if not torch.cuda.is_available():
            print("未检测到可用的 CUDA 设备，请检查显卡和 NVIDIA 驱动。")
            return 1
        print(torch.cuda.get_device_name(0))
        return 0
    from yuki import miner

    if choice in {"4", "5"}:
        args = ["--config", ask_path("矿工 JSON 配置路径")]
        if choice == "4":
            args.append("--dry-run")
    elif choice == "6":
        url = input("协调器 URL：").strip()
        args = ["--url", url, "--wallet", ask_path("钱包路径", home / "worker.yukibak"),
                "--workdir", ask_path("工作目录", home / "jobs")]
        if input("允许访问授权的局域网协调器？[y/N] ").strip().lower() == "y":
            args.extend(["--allow-lan", "--lan-token-file", ask_path("LAN Token 文件路径")])
            certificate = input("自定义 CA 文件路径（可留空）：").strip().strip('"')
            if certificate:
                args.extend(["--cafile", certificate])
    else:
        print("无效选项")
        return 2
    return miner.main(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (EOFError, KeyboardInterrupt):
        raise SystemExit(130)
    except (OSError, ValueError, ImportError) as error:
        print(f"启动失败：{error}")
        raise SystemExit(1)