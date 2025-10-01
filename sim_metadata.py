from enum import Enum, auto

class ConvexRelaxationType(Enum):
    BIRKHOFF = auto()
    SIMPLEX = auto()
    ROW_AND_COLUMN_SUMS = auto()
    GRAMPA = auto()

class MatrixType(Enum):
    GOE = auto()
    ERDOS_RENYI = auto()