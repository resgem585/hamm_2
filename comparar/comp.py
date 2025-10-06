import glob as gb
from test.comparar import comparar

# comparar("Hammp3yP4_conV-p3.sav", "base_completa_p3-gpt-5.sav")
for f in gb.glob("*gpt*.sav"):
    print(f"Comparando {f}")
    comparar("Hammp3yP4_conV-p3_codificado-200.sav", f)

