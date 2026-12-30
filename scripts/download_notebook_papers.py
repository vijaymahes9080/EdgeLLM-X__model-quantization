"""Download all arXiv & direct PDF research papers from the 71-source NotebookLM."""
from pathlib import Path
import urllib.request

OUT_DIR = Path(__file__).resolve().parents[1] / "research" / "papers"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PAPERS = [
    ("2612.05714_Heterogeneous_Edge_SoC_LLM.pdf", "https://arxiv.org/pdf/2612.05714"),
    ("2605.27435_When_NPUs_Not_Faster.pdf", "https://arxiv.org/pdf/2605.27435"),
    ("2410.20011_Edge_Model_Optimization.pdf", "https://arxiv.org/pdf/2410.20011"),
    ("2605.08195_ExecuTorch_Unified_PyTorch.pdf", "https://arxiv.org/pdf/2605.08195"),
    ("2410.03804_FineTuning_Reasoning.pdf", "https://arxiv.org/pdf/2410.03804"),
    ("2506.13404_Effective_Learning_0_5B_SLMs.pdf", "https://arxiv.org/pdf/2506.13404"),
    ("2211.10435_PAL_Program_Aided_LMs.pdf", "https://arxiv.org/pdf/2211.10435"),
    ("2402.02750_KIVI_2bit_KV_Cache.pdf", "https://arxiv.org/pdf/2402.02750"),
    ("2502.15075_KV_AdaQuant_K4V2.pdf", "https://arxiv.org/pdf/2502.15075"),
    ("2604.04722_Dont_Waste_Bits_Adaptive_KV.pdf", "https://arxiv.org/pdf/2604.04722"),
    ("2406.16858_EAGLE2_Dynamic_Draft_Trees.pdf", "https://arxiv.org/pdf/2406.16858"),
    ("2505.21594_Speculative_Edge_Cloud_Early_Exits.pdf", "https://arxiv.org/pdf/2505.21594"),
    ("2510.26577_CAST_Dynamic_Tree_Construction.pdf", "https://arxiv.org/pdf/2510.26577"),
    ("2510.13161_Mirror_Speculative_Decoding.pdf", "https://arxiv.org/pdf/2510.13161"),
    ("2503.00491_Speculative_Decoding_Tutorial.pdf", "https://arxiv.org/pdf/2503.00491"),
    ("mlperfnpu_RAW_Power_Centric_Edge_SoC.pdf", "https://re.public.polimi.it/bitstream/11311/1328650/1/mlperfnpu_RAW.pdf"),
    ("Mainardi_Speculative_Decoding_SLMs.pdf", "https://pure.tue.nl/ws/files/382813145/Mainardi_L.pdf"),
]


def main():
    ok, fail = 0, 0
    for fname, url in PAPERS:
        dest = OUT_DIR / fname
        if dest.exists() and dest.stat().st_size > 10_000:
            print(f"SKIP (exists): {fname}")
            ok += 1
            continue
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "EDGE-LLM-X-Research/1.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = resp.read()
            if data[:4] == b"%PDF":
                dest.write_bytes(data)
                print(f"OK ({len(data)//1024} KB): {fname}")
                ok += 1
            else:
                print(f"SKIP (not PDF): {fname}")
                fail += 1
        except Exception as e:
            print(f"FAIL ({e}): {fname}")
            fail += 1
    print(f"Done: {ok} downloaded/verified, {fail} skipped/failed.")


if __name__ == "__main__":
    main()
