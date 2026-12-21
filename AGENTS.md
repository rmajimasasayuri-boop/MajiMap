# Maji Map

- 患者用アプリ: `docs/index.html`。職員用アプリ: `docs/staff/index.html`（別URLの別アプリ）。
- 職員用の `docs/staff/index.html` は `tools/build_staff_app.py` が `docs/index.html` から生成します。手で編集しないでください。
- `docs/index.html` を変更したら、必ず `python3 tools/build_staff_app.py` を実行して職員用も作り直し、両方を同じコミットに含めてください。検索バー・候補欄・ポップアップは患者用と職員用で共通です。
- 職員専用の経路・データは `docs/staff-guide/` にあります。
