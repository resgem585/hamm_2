from typing import List, Dict, Any
import json
import os


# =======================
# HELPERS
# =======================
def chunk(lst: List[Any], n: int):
    """Divide lista en lotes de tamaño n"""
    for i in range(0, len(lst), n):
        yield lst[i:i + n]


SIN_SUB = "_SIN_SUBNETO"


def flatten_book(book: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Aplana el libro tolerando:
      • NETO -> [items]
      • NETO -> { SUBNETO -> [items] }
      • NETO -> { SUBNETO -> { SUB-SUB-NETO -> [items] } }

    Devuelve lista de dicts con:
      {code:int, label:str, neto:str, subneto:str, subsubneto: str|None}
    (La clave 'subsubneto' se agrega sin romper compatibilidad. Puede ser None.)
    """
    codigos: List[Dict[str, Any]] = []
    root = book.get(ROOT_NAME, {}) or {}

    for neto, node in root.items():
        # Caso A: NETO es una lista → lo tratamos como un SUBNETO sintético
        if isinstance(node, list):
            sub_dict = {SIN_SUB: node}

        # Caso B/C: NETO es un dict (o bien SUBNETO->lista, o SUBNETO->dict de SUB-SUB-NETO)
        elif isinstance(node, dict):
            sub_dict = node

        else:
            # Nodo inesperado; lo saltamos de forma segura
            continue

        for subneto, items in sub_dict.items():
            # B.1: SUBNETO -> lista de items
            if isinstance(items, list):
                for it in items:
                    code = int(it["code"])
                    label = str(it["label"])
                    codigos.append({
                        "code": code,
                        "label": label,
                        "neto": neto,
                        "subneto": subneto,
                        "subsubneto": None
                    })

            # C.1: SUBNETO -> dict de { SUB-SUB-NETO -> [items] }
            elif isinstance(items, dict):
                for subsubneto, subitems in items.items():
                    if not isinstance(subitems, list):
                        # Cualquier forma rara la saltamos; robustez
                        continue
                    for it in subitems:
                        code = int(it["code"])
                        label = str(it["label"])
                        codigos.append({
                            "code": code,
                            "label": label,
                            "neto": neto,
                            "subneto": subneto,
                            "subsubneto": subsubneto
                        })

            else:
                # Formato inesperado; lo saltamos sin romper
                continue

    return codigos


def compact_code_list(codigos: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Compacta libro a pares {code, ejemplos} para ahorrar tokens.
    (Se conserva el mismo nombre y firma.)
    """
    return [{"code": int(c["code"]), "ejemplos": str(c["label"])} for c in codigos]


def safe_usage(u) -> Dict[str, int]:
    """Extrae métricas de uso de tokens de forma segura."""
    if not u:
        return {}
    out = {}
    for k in ("input_tokens", "output_tokens", "total_tokens",
              "prompt_cache_hit_tokens", "prompt_cache_miss_tokens",
              "cached_input_tokens", "cached_output_tokens"):
        v = getattr(u, k, None)
        if v is not None:
            out[k] = int(v)
    return out


def write_json(path: str, obj: Any):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_jsonl(path: str, rows: List[Dict[str, Any]]):
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def save_assignments_files(all_rows_codes: List[List[int]], num_vars: int):
    """Guarda JSON y CSV con las asignaciones completas alineadas a la BDD."""
    # JSON (lista por fila)
    write_json(os.path.join(OUT_DIR, "p3_llm_asignaciones.json"), all_rows_codes)
