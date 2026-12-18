# SynthAudit：生成式表格数据增强的标签访问审计

本项目研究一个具体问题：少数类标签稀缺时，生成式增广的收益有多少来自生成器对下游不可见标签的访问。
我们在 UCI Adult 与 Bank Marketing 上从头实现 VAE、WGAN-GP 与 DDPM，并加入 CTGAN 外部基线，
比较全标签增广、朴素标签预算与泄漏对照三种协议下的下游效用、保真度、TSTR、子群体差异与记录级泄漏探针。

最终报告：[report/SynthAudit_报告.pdf](report/SynthAudit_报告.pdf)（DOCX 同目录）

## 主要结果

- Adult 10% 标签：DDPM 朴素增广 +0.0339，泄漏对照后 −0.0078；Bank 上 +0.0662 → +0.0231。
- GAN 在 10% 标签下是反向案例：朴素 −0.0183，对照后 +0.0176；VAE 在所有预算下均为负。
- 4×4 标签访问界面：DDPM 在 g>d / g=d / g<d 为 +0.0149 / −0.0060 / −0.0149，GAN 为 −0.0181 / −0.0071 / −0.0037。
- CTGAN 外部基线复现同样模式：10% 朴素 +0.0242，对照 +0.0091。
- 记录级成员推断 AUC 约 0.52，标签泄漏主要在分布层面，而不是逐条复制。

## 项目结构

- `src/`：数据预处理、VAE / WGAN-GP / DDPM、训练与采样、评价指标、下游评估。
- `scripts/`：数据审计、生成器训练、标签预算与泄漏对照、TSTR、子群体、泄漏探针、CTGAN、分析与报告生成。
- `results/tables/`：汇总结果表（CSV）；`results/figures/`：报告图。
- `report/`：最终报告（PDF/DOCX）与 Markdown 源文件。

## 复现

```powershell
pip install -r requirements.txt
python scripts/download_data.py
python scripts/run_eda.py
python scripts/run_data_audit.py
python scripts/run_generation.py
python scripts/run_evaluation.py
python scripts/run_generation_budget.py --budgets 0.1 0.25 0.5 --models ddpm vae gan --seeds 0 1 2 3 4
python scripts/run_budget_eval.py --dataset adult --ratio 0.05 --budgets 0.1 0.25 0.5 --models ddpm vae gan --seeds 0 1 2 3 4 --controlled --out table_label_budget_controlled.csv
python scripts/run_label_budget.py
python scripts/run_leakage_analysis.py
python scripts/run_label_equivalence.py
python scripts/run_access_grid.py
python scripts/build_report_v2.py
```
