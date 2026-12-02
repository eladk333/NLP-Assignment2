Part A scripts are in partA, Part B scripts in partB (run them from inside partB).

Put the data here before running: partB/data/data-pos (from pos.tgz) and partB/data/data-ner (from ner.tgz).

B.0    b0_roberta.py, b0_search.py, b0_baseline.py
B.1.1  python b1_1.py
B.1.2  python b1_2.py
B.1.3  python roberta_encode.py vectors
       python roberta_encode.py masks
       python b1_3.py
       python b1_3b.py --final
B.2    python b2_encode.py
       python b2_ner.py 13
