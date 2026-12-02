"""Pivot certificate: the table of the note from the records of pivotfloor_table.py.

Usage: python pivotfloor_report.py TABLE.jsonl [TABLE2.jsonl ...]   (prints a Markdown table)
"""
import json
import sys


def main():
    rows = []
    for path in sys.argv[1:]:
        rows += [json.loads(line) for line in open(path)]
    rows.sort(key=lambda r: (r['tau'], r['n'], r['T']))
    print('| tau | n | T | gamma, one side (part (i)) | gamma, all groups | binding size | rho | rho of the means | '
          'floor on r | failure bound: groups, rho, members, total |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for r in rows:
        A = r['full']
        tau = '1/16' if abs(r['tau'] - 0.0625) < 1e-12 else f"{r['tau']:g}"
        if A['gamma'] > 0:
            bind = min(A['sizes'].items(), key=lambda kv: kv[1]['gamma_j'])[0]
            fails = f"{A['fail_groups']:.4f}, 0.0020, {A['fail_members']:.1e}, {A['fail_total']:.4f}"
            floor = f"{r['r']:.3f}" if A['ok'] else 'none (total above 0.05)'
            gam = f"{A['gamma']:.3f}"
        else:
            bind, fails, floor, gam = '-', '-', 'none', 'none'
        gi = f"{r['part_i']['gamma']:.3f}" if r['part_i']['gamma'] > 0 else 'none'
        print(f"| {tau} | {r['n']} | {r['T']:,} | {gi} | {gam} | {bind} | {r['rho']:.3f} | {r['rho_means']:.3f} | "
              f"{floor} | {fails} |")


if __name__ == '__main__':
    main()
