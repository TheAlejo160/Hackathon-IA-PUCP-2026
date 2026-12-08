"""Exporta V25 sin aprobación del gate, por autorización explícita del propietario.

V25 pasó 12/12 en desarrollo, pero perdió el bloque independiente del 1 de abril:
−0,00091469 en horario CSV, con IC95 [−0,00181; −0,00012]. El propietario pidió el
CSV para compararlo con V18. Este envoltorio solo omite `exigir_aprobacion`: control
V18, hashes y verificación del CSV siguen activos.
"""
import json
from datetime import datetime, timezone

import torch

from train import exportar_v25
from train import experimento_v18_bagging as v18

MOTIVO = (
    "Excepción autorizada por el propietario el 2026-12-08 para comparar con V18. V25 no "
    "aprobó el protocolo: perdió el bloque independiente del 1 de abril (horario CSV "
    "−0,00091469, IC95 [−0,00181, −0,00012]). No es un candidato validado."
)


def main():
    exportar_v25.exigir_aprobacion = lambda ruta: None
    torch.set_num_threads = lambda n, _f=torch.set_num_threads: _f(2)  # menos calor en el Mac mini
    destino = v18.SALIDAS / "candidato_v25_mps"
    exportar_v25.exportar(destino)
    (destino / "autorizacion_v25.json").write_text(json.dumps({
        "fecha_utc": datetime.now(timezone.utc).isoformat(), "motivo": MOTIVO,
        "resultado_causal_sha256": v18.v17.sha256(exportar_v25.RESULTADOS),
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
