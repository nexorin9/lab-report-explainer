"""adapters package.

LIS / HIS / EMR 数据源适配层。首版仅含 LIS 文件适配（CSV / JSON），
后续可加 HIS / EMR 等。
"""

from lab_report_explainer.adapters.lis_file import (
    BindingWarning,
    bind_entity,
    bind_entities,
)

__all__ = [
    "BindingWarning",
    "bind_entity",
    "bind_entities",
]