"""Исполнение ноутбука с сохранением output'ов вопреки sandbox-запрету kill.

nbconvert в tclaude-песочнице всегда падает на финальном cleanup ядра
(SIGINT -> EPERM) и НЕ сохраняет результат. NotebookClient выполняет ячейки
до cleanup, поэтому ловим PermissionError и пишем ноутбук из памяти.
"""
import argparse
import sys

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook")
    parser.add_argument("--timeout", type=int, default=2400)
    parser.add_argument("--startup-timeout", type=int, default=300)
    args = parser.parse_args()

    nb = nbformat.read(args.notebook, as_version=4)
    client = NotebookClient(
        nb, timeout=args.timeout, startup_timeout=args.startup_timeout,
        kernel_name="python3",
    )
    try:
        client.execute()
    except CellExecutionError as exc:
        # ошибка ячейки: ноутбук всё равно сохраняем (с output'ами до падения)
        nbformat.write(nb, args.notebook)
        print(f"cell error (ноутбук сохранён): {exc.ename}: {exc.evalue}")
        return 1
    except PermissionError as exc:
        # sandbox не даёт убить ядро — это ПОСЛЕ выполнения всех ячеек
        nbformat.write(nb, args.notebook)
        print(f"выполнено; cleanup ядра запрещён песочницей ({exc}) — сохранено")
        return 0
    nbformat.write(nb, args.notebook)
    print("выполнено и сохранено")
    return 0


if __name__ == "__main__":
    sys.exit(main())
