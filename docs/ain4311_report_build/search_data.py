"""Literature search log: queries, the 105 distinct records, screening decisions, and the numbers derived from them.

Every number in the report comes from this file, so the counts cannot drift from the log.
"""

from collections import Counter

# n, query, restriction, raw results returned, distinct records first seen in this query
QUERIES = [
    (1, "floor plan generation diffusion model", "arXiv", 9),
    (2, "floorplan generation generative adversarial network graph-constrained", "arXiv, CVF Open Access, SpringerLink", 9),
    (3, "floor plan layout generation constraints room count area", "arXiv, ACM DL, IEEE Xplore", 9),
    (4, "CubiCasa5K floorplan dataset multi-task", "none", 10),
    (5, "RPLAN data-driven interior plan generation residential buildings", "none", 10),
    (6, "denoising diffusion probabilistic models improved cosine noise schedule", "arXiv, NeurIPS, PMLR", 9),
    (7, "classifier-free diffusion guidance", "arXiv", 9),
    (8, "HouseDiffusion vector floorplan generation diffusion", "none", 9),
    (9, "floor plan generation transformer autoregressive layout residential", "arXiv, CVF Open Access, ACM DL", 9),
    (10, "generative design floor plan validation building code compliance structural feasibility", "none", 9),
    (11, "Denoising Diffusion Probabilistic Models Ho Jain Abbeel", "arXiv, NeurIPS", 10),
    (12, "High-Resolution Image Synthesis with Latent Diffusion Models cross-attention conditioning", "arXiv, CVF Open Access", 9),
    (13, "U-Net convolutional networks for biomedical image segmentation", "arXiv, SpringerLink", 9),
    (14, "Denoising Diffusion Implicit Models DDIM Song Meng Ermon", "arXiv, OpenReview", 10),
    (15, "Demystifying MMD GANs kernel inception distance KID unbiased", "arXiv, OpenReview", 10),
    (16, "floor plan generation raster semantic mask pixel space walls rooms doors diffusion", "arXiv, CVF, ACM DL, IEEE Xplore", 9),
    (17, "floor plan image to 3D model reconstruction wall extrusion vectorization", "arXiv, CVF Open Access, IEEE Xplore", 9),
    (18, "LLM floor plan generation verifiable rewards numerical constraints area", "none", 10),
]

# reason codes for exclusion
REASONS = {
    "E1": "Not a scholarly article (patent, repository, web, directory or listing page)",
    "E3": "Different application domain or unrelated technique",
    "E4": "Floor-plan recognition or reconstruction from images or scans (different task)",
    "E5": "Diffusion, guidance or noise-schedule variants and theory beyond this project's design choices",
    "E6": "Floor-plan generation, redundant with a retained work of the same method family",
    "E7": "Secondary description of a retained work, or could not be assessed",
}
REASON_ORDER = ["E1", "E3", "E4", "E5", "E6", "E7"]

# id, short title, first query, decision ("keep" or reason code), locator
R = [
    (1, "ChatHouseDiffusion: prompt-guided generation and editing of floor plans", 1, "keep", "arXiv:2410.11908"),
    (2, "GRE-Diff: Gaussian room embeddings for structured layout diffusion", 1, "keep", "arXiv:2607.08086"),
    (3, "Text semantics to flexible design: residential layout generation with Stable Diffusion", 1, "keep", "arXiv:2501.09279"),
    (4, "Directly from Alpha to Omega: controllable end-to-end vector floor plan generation", 1, "E6", "arXiv:2602.20377"),
    (5, "From text to blueprint: text-to-image tools for floor plan creation", 1, "E6", "arXiv:2405.17236"),
    (6, "GFLAN: generative functional layouts", 1, "E6", "arXiv:2512.16275"),
    (7, "HouseLLM: LLM-assisted two-phase text-to-floorplan generation", 1, "E6", "arXiv:2411.12279"),
    (8, "HouseDiffusion: vector floorplan generation via a diffusion model", 1, "keep", "arXiv:2211.13287"),
    (9, "MSD: a benchmark dataset for floor plan generation of building complexes", 1, "keep", "arXiv:2407.10121"),
    (10, "House-GAN: relational GAN for graph-constrained house layout generation", 2, "keep", "arXiv:2003.06988"),
    (11, "Graph constrained multiple schemes generation for campus layout", 2, "E6", "Springer chapter"),
    (12, "House-GAN++: generative adversarial layout refinement network", 2, "keep", "arXiv:2103.02574"),
    (13, "ResPlan: a large-scale vector-graph dataset of 17,000 residential floor plans", 3, "keep", "arXiv:2508.14006"),
    (14, "Graph2Plan: learning floorplan generation from layout graphs", 3, "keep", "arXiv:2004.13204"),
    (15, "DStruct2Design: data and benchmarks for data structure driven generative floor plan design", 3, "keep", "arXiv:2407.15723"),
    (16, "HypergraphFormer: hypergraphs from LLMs for editable floor plan generation", 3, "E6", "arXiv:2605.18932"),
    (17, "What a comfortable world: ergonomic principles guided apartment layout generation", 3, "E6", "arXiv:2604.08411"),
    (18, "Constrained layout generation with factor graphs", 3, "E6", "arXiv:2404.00385"),
    (19, "A theory of L-shaped floor-plans", 3, "E6", "arXiv:2205.14434"),
    (20, "CubiCasa5K: a dataset and an improved multi-task model for floorplan image analysis", 4, "keep", "arXiv:1904.01920"),
    (21, "CubiCasa5k code repository (fork)", 4, "E1", "github.com"),
    (22, "CubiCasa5k code repository (official)", 4, "E1", "github.com"),
    (23, "PlanCraft: sketch, refine and furnish 3D residential scene generation", 5, "E6", "arXiv:2607.23491"),
    (24, "Data-driven interior plan generation for residential buildings (RPLAN)", 5, "keep", "ACM TOG 38(6)"),
    (25, "Persian-language article on latent diffusion for residential design", 5, "E7", "modares.ac.ir"),
    (26, "Deep learning for automated 3D floor plan generation", 5, "E6", "jcsce.vnu.edu.vn"),
    (27, "rplanpy utilities repository", 5, "E1", "github.com"),
    (28, "PUBLICPLAN dataset record (Spanish competition layouts)", 5, "E6", "dau.url.edu"),
    (29, "PlanNet (TVCG 2023)", 5, "E6", "hongbofu.people.ust.hk"),
    (30, "Improved denoising diffusion probabilistic models", 6, "keep", "arXiv:2102.09672"),
    (31, "Improved noise schedule for diffusion training", 6, "E5", "arXiv:2407.03297"),
    (32, "Enhancing diffusion models for high-quality image generation", 6, "E5", "arXiv:2412.14422"),
    (33, "Cosine annealing optimized denoising diffusion error correction codes", 6, "E3", "arXiv:2405.03638"),
    (34, "Improving denoising diffusion models via simultaneous estimation of image and noise", 6, "E5", "arXiv:2310.17167"),
    (35, "Improving vector-quantized image modeling with latent consistency-matching diffusion", 6, "E3", "arXiv:2410.14758"),
    (36, "Classifier-free diffusion guidance", 7, "keep", "arXiv:2207.12598"),
    (37, "Classifier-free guidance with adaptive scaling", 7, "E5", "arXiv:2502.10574"),
    (38, "Null-text guidance in diffusion models is secretly a cartoon-style creator", 7, "E5", "arXiv:2305.06710"),
    (39, "Diffusion models without classifier-free guidance", 7, "E5", "arXiv:2502.12154"),
    (40, "Stage-wise dynamics of classifier-free guidance in diffusion models", 7, "E5", "arXiv:2509.22007"),
    (41, "Incorporating classifier-free guidance in diffusion model-based recommendation", 7, "E3", "arXiv:2409.10494"),
    (42, "An overview of diffusion models for generative artificial intelligence", 7, "E5", "arXiv:2412.01371"),
    (43, "Boundary-constrained diffusion models for floorplan generation: realism and diversity", 8, "keep", "arXiv:2602.01949"),
    (44, "Computer-aided layout generation for building design: a review", 9, "keep", "arXiv:2504.09694"),
    (45, "Unified vector floorplan generation via markup representation", 9, "E6", "arXiv:2604.04859"),
    (46, "Tokenizing buildings: a transformer for layout synthesis", 9, "E6", "arXiv:2512.04832"),
    (47, "TLC-Plan: two-level codebook network for vector floorplan generation", 9, "E6", "arXiv:2602.07100"),
    (48, "Skip-connected neural networks with layout graphs for floor plan auto-generation", 9, "E6", "arXiv:2309.13881"),
    (49, "End-to-end graph-constrained vectorized floorplan generation with panoptic refinement", 9, "keep", "arXiv:2207.13268"),
    (50, "GreenPlanner: energy-aware and function-feasible floorplan layout generation", 10, "keep", "arXiv:2512.00406"),
    (51, "Agentic AI for architecture and design (industry web page)", 10, "E1", "metavert.io"),
    (52, "Generative AI for architecture and design (industry web page)", 10, "E1", "metavert.io"),
    (53, "AI floor plan generation tools (newsletter page)", 10, "E1", "studiomatrx.org"),
    (54, "Research laboratory web page", 10, "E1", "honma-lab.iis.u-tokyo.ac.jp"),
    (55, "Author directory page (ACL Anthology)", 10, "E1", "aclanthology.org"),
    (56, "Generative design (glossary page)", 10, "E1", "nomic.ai"),
    (57, "Author directory page (ACL Anthology)", 10, "E1", "aclanthology.org"),
    (58, "Convergence of the denoising diffusion probabilistic models", 11, "E5", "arXiv:2406.01320"),
    (59, "Spatio-temporal latent DDPMs for reduced-order modeling of dynamical systems", 11, "E3", "arXiv:2609.17768"),
    (60, "Diffusion models under low-noise regime", 11, "E5", "arXiv:2506.07841"),
    (61, "On calibrating diffusion probabilistic models", 11, "E5", "arXiv:2302.10688"),
    (62, "Improving joint embedding predictive architecture with diffusion noise", 11, "E3", "arXiv:2507.15216"),
    (63, "Denoising diffusion probabilistic models", 11, "keep", "arXiv:2006.11239"),
    (64, "Improving DDPMs via exploiting shared representations", 11, "E5", "arXiv:2311.16353"),
    (65, "High-resolution image synthesis with latent diffusion models", 12, "keep", "arXiv:2112.10752"),
    (66, "SDXL: improving latent diffusion models for high-resolution image synthesis", 12, "E5", "arXiv:2307.01952"),
    (67, "Cascaded latent diffusion models for high-resolution chest X-ray synthesis", 12, "E3", "arXiv:2303.11224"),
    (68, "U-Net: convolutional networks for biomedical image segmentation", 13, "keep", "arXiv:1505.04597"),
    (69, "U-Net-and-a-half: biomedical segmentation with multiple expert annotations", 13, "E3", "arXiv:2108.04658"),
    (70, "Invited talk: U-Net convolutional networks (Springer abstract)", 13, "E7", "Springer chapter"),
    (71, "AID-U-Net: semantic segmentation of biomedical images", 13, "E3", "PMC9777521"),
    (72, "Sharp U-Net: depthwise convolutional network for biomedical segmentation", 13, "E3", "arXiv:2107.12461"),
    (73, "Patent: noise suppression for wave-CAIPI", 13, "E1", "USPTO 10895622"),
    (74, "Denoising diffusion implicit models", 14, "keep", "arXiv:2010.02502"),
    (75, "Denoising diffusion gamma models", 14, "E5", "arXiv:2110.05948"),
    (76, "Directly denoising diffusion models", 14, "E5", "arXiv:2405.13540"),
    (77, "Is your conditional diffusion model actually denoising?", 14, "E5", "arXiv:2512.18736"),
    (78, "Diffusion models for implicit image segmentation ensembles", 14, "E3", "arXiv:2112.03145"),
    (79, "Improved DDIM sampling with moment matching Gaussian mixtures", 14, "E5", "arXiv:2311.04938"),
    (80, "Patent: model based document image enhancement (11769239)", 14, "E1", "USPTO 11769239"),
    (81, "Patent: model based document image enhancement (12045967)", 14, "E1", "USPTO 12045967"),
    (82, "Understanding diffusion models via code execution", 14, "E5", "arXiv:2512.07201"),
    (83, "Demystifying MMD GANs (kernel inception distance)", 15, "keep", "arXiv:1801.01401"),
    (84, "Rethinking FID: towards a better evaluation metric for image generation", 15, "keep", "arXiv:2401.09603"),
    (85, "High fidelity speech synthesis with adversarial networks", 15, "E3", "arXiv:1909.11646"),
    (86, "MID: mask-image distributional divergence for medical segmentation evaluation", 15, "E3", "arXiv:2610.17354"),
    (87, "Erasing thousands of concepts from text-to-image diffusion models", 15, "E3", "arXiv:2604.16481"),
    (88, "SemLayoutDiff: semantic layout generation with a diffusion model (indoor scenes)", 16, "E3", "arXiv:2508.18597"),
    (89, "Raster2Seq: polygon sequence generation for floorplan reconstruction", 16, "E4", "arXiv:2602.09016"),
    (90, "Boundary conditioned floor layout generation with a diffusion model", 16, "E6", "ACM DL 10.1145/3681756.3697884"),
    (91, "Automating computational design with generative AI", 16, "E3", "arXiv:2307.02511"),
    (92, "FloorSAM: SAM-guided floorplan reconstruction", 16, "E4", "arXiv:2509.15750"),
    (93, "Automatic reconstruction of semantic 3D models from 2D floor plans", 17, "E4", "arXiv:2306.01642"),
    (94, "Raster-to-Vector: revisiting floorplan transformation", 17, "keep", "ICCV 2017"),
    (95, "Residential floor plan recognition and reconstruction", 17, "keep", "CVPR 2021"),
    (96, "Versailles-FP dataset: wall detection in ancient floor plans", 17, "E4", "arXiv:2103.08064"),
    (97, "Patent: streamlined construction of 3D building and navigation network", 17, "E1", "US 12229884"),
    (98, "Progressive model-driven approach for 3D modeling of indoor spaces", 17, "E4", "PMC10346688"),
    (99, "Evidence-gated multimodal parsing and vectorization of architectural floor plans", 17, "E4", "arXiv:2609.25615"),
    (100, "Generative floor plan design with LLMs via reinforcement learning with verifiable rewards", 18, "keep", "arXiv:2605.14117"),
    (101, "Researcher directory page (Mila)", 18, "E1", "mila.quebec"),
    (102, "Researcher directory page (Mila)", 18, "E1", "mila.quebec"),
    (103, "Researcher directory page (Mila)", 18, "E1", "mila.quebec"),
    (104, "Researcher directory page (Mila)", 18, "E1", "mila.quebec"),
    (105, "Conference listing page (NeurIPS poster page)", 18, "E1", "neurips.cc"),
]

assert [r[0] for r in R] == list(range(1, 106)), "record ids must be 1..105"
assert all(r[3] == "keep" or r[3] in REASONS for r in R)

new_per_query = Counter(r[2] for r in R)
QUERY_ROWS = [(n, q, restr, raw, new_per_query[n]) for n, q, restr, raw in QUERIES]
assert sum(row[4] for row in QUERY_ROWS) == len(R)

identified = sum(q[3] for q in QUERIES)
screened = len(R)
retained = sum(1 for r in R if r[3] == "keep")
excluded_counter = Counter(r[3] for r in R if r[3] != "keep")
SUMMARY = dict(
    queries=len(QUERIES),
    identified=identified,
    duplicates=identified - screened,
    screened=screened,
    excluded=screened - retained,
    retained=retained,
    excluded_by_reason=[(REASONS[c], excluded_counter[c]) for c in REASON_ORDER],
    reason_counts={c: excluded_counter[c] for c in REASON_ORDER},
)
assert SUMMARY["excluded"] == sum(excluded_counter.values())
# the keep list, by record id, mapped to citation keys used in the report
KEEP_KEYS = {
    24: "RPLAN", 10: "HouseGAN", 12: "HouseGANpp", 14: "Graph2Plan", 49: "Liu2022", 8: "HouseDiff", 3: "Qiu2025", 1: "ChatHD",
    43: "Stoppani", 2: "GREDiff", 44: "Review", 20: "CubiCasa", 13: "ResPlan", 9: "MSD", 15: "DStruct", 100: "RLVR",
    63: "DDPM", 30: "IDDPM", 74: "DDIM", 36: "CFG", 65: "LDM", 68: "UNet", 83: "KID", 84: "CMMD", 50: "GreenPlanner",
    94: "R2V", 95: "Lv",
}
assert set(KEEP_KEYS) == {r[0] for r in R if r[3] == "keep"}

if __name__ == "__main__":
    import csv
    import sys

    print(SUMMARY)
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["record", "title", "first_query", "decision", "exclusion_reason", "locator"])
            for rid, title, q, dec, loc in R:
                w.writerow([rid, title, q, "retained" if dec == "keep" else "excluded", "" if dec == "keep" else REASONS[dec], loc])
        print("wrote", sys.argv[1])
