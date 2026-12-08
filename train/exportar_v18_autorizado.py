"""Exporta V18 con la puerta causal saltada por autorización explícita del propietario.

V18 midió en el corte 2024061600 +0,00150 (horario CSV), +0,00021 (control) y
+0,00161 (todas las horas), sin canal sobre el límite de 0,5 %. El control quedó
bajo el margen predeclarado de +0,0005, por lo que `aprobar` lo rechaza. Este
envoltorio solo omite esa comprobación; hashes, paridad V14/V17 y verificación
del CSV siguen activos. No edita experimento_v18_bagging.py para no invalidar
sus huellas ni sus cachés.
"""
import json
from datetime import datetime, timezone

from train import experimento_v18_bagging as v18

MOTIVO = (
    "Excepción autorizada por el propietario el 2026-12-08: el tramo control del corte "
    "2024061600 ganó +0,00021, bajo el margen predeclarado de +0,0005; los demás tramos "
    "superan el margen y ningún canal excede el límite de regresión de 0,5 %."
)


def main():
    leer = v18._leer_json

    def leer_autorizado(ruta):
        informe = leer(ruta)
        if ruta.name == "resultados_v18.json":
            assert informe["resumen"]["estado"] == "medido" and informe["mps_disponible"] is True
            assert all(f["delta_skill"] > 0 for f in informe["detalle"])
            informe["resumen"]["aceptado"] = True
        return informe

    v18._leer_json = leer_autorizado
    v18.aprobar = lambda filas, cortes: True
    destino = v18.SALIDAS / "candidato_v18_mps"
    v18.exportar((v18.ROOT / "data").resolve(), v18.SALIDAS / "experimentos_v18_mps", destino)
    (destino / "autorizacion_v18.json").write_text(json.dumps({
        "fecha_utc": datetime.now(timezone.utc).isoformat(),
        "motivo": MOTIVO,
        "resultado_causal_sha256": v18.v17.sha256(v18.SALIDAS / "experimentos_v18_mps" / "resultados_v18.json"),
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
