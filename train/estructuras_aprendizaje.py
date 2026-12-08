"""Estructuras para conservar historia causal y seleccionar expertos."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, Iterator, TypeVar

import numpy as np

T = TypeVar("T")


@dataclass(slots=True)
class _NodoLista(Generic[T]):
    valor: T
    siguiente: _NodoLista[T] | None = None


class HistorialEnlazado(Generic[T]):
    """Almacena registros en orden de llegada y permite congelar una vista causal."""

    def __init__(self) -> None:
        self._cabeza: _NodoLista[T] | None = None
        self._cola: _NodoLista[T] | None = None
        self._longitud = 0

    def append(self, valor: T) -> None:
        nodo = _NodoLista(valor)
        if self._cola is None:
            self._cabeza = nodo
        else:
            self._cola.siguiente = nodo
        self._cola = nodo
        self._longitud += 1

    def __iter__(self) -> Iterator[T]:
        actual = self._cabeza
        while actual is not None:
            yield actual.valor
            actual = actual.siguiente

    def __len__(self) -> int:
        return self._longitud

    def snapshot(self) -> tuple[T, ...]:
        return tuple(self)


@dataclass(frozen=True, slots=True)
class HojaExperto:
    experto: int
    peso: float


@dataclass(frozen=True, slots=True)
class NodoDecision:
    caracteristica: int
    umbral: float
    izquierda: HojaExperto
    derecha: HojaExperto


class ArbolBinarioExpertos:
    """Árbol de decisión de un nivel; cada hoja combina un experto y su peso."""

    def __init__(self, raiz: HojaExperto | NodoDecision) -> None:
        self.raiz = raiz

    def aplicar(self, caracteristicas: np.ndarray, diferencias: np.ndarray) -> np.ndarray:
        if isinstance(self.raiz, HojaExperto):
            return self.raiz.peso * diferencias[..., self.raiz.experto]

        hoja_izquierda = self.raiz.izquierda
        hoja_derecha = self.raiz.derecha
        mascara = caracteristicas[..., self.raiz.caracteristica] <= self.raiz.umbral
        return np.where(
            mascara,
            hoja_izquierda.peso * diferencias[..., hoja_izquierda.experto],
            hoja_derecha.peso * diferencias[..., hoja_derecha.experto],
        )

    def serializar(self) -> np.ndarray:
        if isinstance(self.raiz, HojaExperto):
            hoja = self.raiz
            return np.asarray(
                [-1, 0.0, hoja.experto, hoja.peso, hoja.experto, hoja.peso],
                dtype=np.float64,
            )
        return np.asarray(
            [
                self.raiz.caracteristica,
                self.raiz.umbral,
                self.raiz.izquierda.experto,
                self.raiz.izquierda.peso,
                self.raiz.derecha.experto,
                self.raiz.derecha.peso,
            ],
            dtype=np.float64,
        )

    @classmethod
    def deserializar(cls, valores: np.ndarray) -> ArbolBinarioExpertos:
        arreglo = np.asarray(valores, dtype=np.float64)
        if arreglo.shape != (6,) or not np.isfinite(arreglo).all():
            raise ValueError("El árbol serializado debe tener seis valores finitos.")

        caracteristica, umbral, experto_izq, peso_izq, experto_der, peso_der = arreglo
        if experto_izq < 0 or experto_der < 0 or int(experto_izq) != experto_izq or int(experto_der) != experto_der:
            raise ValueError("Los índices de experto deben ser enteros no negativos.")
        if caracteristica == -1:
            return cls(HojaExperto(int(experto_izq), float(peso_izq)))
        if caracteristica < 0 or int(caracteristica) != caracteristica:
            raise ValueError("El índice de característica debe ser -1 o un entero no negativo.")
        return cls(
            NodoDecision(
                int(caracteristica),
                float(umbral),
                HojaExperto(int(experto_izq), float(peso_izq)),
                HojaExperto(int(experto_der), float(peso_der)),
            )
        )
