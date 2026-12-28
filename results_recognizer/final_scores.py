"""Scores of the five recognizers (Kaggle, notebook version 1, 2026-12-28, audit passed). Order: signer left out A, B, C, D, E."""
# Landmark classifier: images in which no hand was found count as errors (final_table.json; the first run had counted them as the letter A).
NEW = {"both": {"acc": [.875907, .93258, .939222, .891364, .90604], "f1": [.871444, .932911, .934954, .883937, .89841], "top3": [.981988, .986545, .992981, .983959, .969175]},
 "image": {"acc": [.814378, .902504, .894945, .861335, .860272], "f1": [.806467, .90473, .889453, .853572, .852376], "top3": [.963816, .976687, .98432, .974152, .962369]},
 "landmark": {"acc": [0.826413, 0.855879, 0.882476, 0.762202, 0.893757], "f1": [0.830228, 0.85265, 0.883569, 0.762254, 0.882912], "top3": [0.93098, 0.959131, 0.956694, 0.919644, 0.965811]}}
MAIN = {"both": {"acc": [.985617, .987551, .985055, .985688, .986461], "f1": [.98553, .987443, .985024, .985567, .986313]},
 "image": {"acc": [.964202, .965995, .964272, .965784, .963991], "f1": [.963837, .965634, .963946, .965346, .963543]},
 "landmark": {"acc": [0.800366, 0.797306, 0.800401, 0.796076, 0.797588], "f1": [0.856322, 0.852926, 0.856016, 0.851576, 0.853256]}}
POOL = {"new": [.82187, .86307, .90995, .86278, .85683], "main": [.96768, .96867, .96789, .96839, .96983]}      # image network with the milder augmentation
FT4 = [.7717, .8531, .8762, .7605, .8118]                                                                       # image network, four signers only, milder augmentation (Colab)
LM4 = [.82417, .8182, .88225, .73634, .83568]      # landmark classifier, four signers only, mean of five seeds (laptop, landmarks_local.csv)
