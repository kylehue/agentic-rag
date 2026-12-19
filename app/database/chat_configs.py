from sqlalchemy import REAL, Column, String, Text

from app.database.base import Base


class ChatConfig(Base):
    """A chat's pipeline configuration, persisted so it survives a restart.

    A per-chat profile is built from the effective config stored here. The
    config is the full, effective pipeline (merged with the server defaults),
    not a sparse override, so a profile can be reconstructed from one row.
    """

    __tablename__ = "__chat_configs__"

    chat_id = Column(
        String,
        primary_key=True,
        doc="The chat this config belongs to; also its profile's collection key.",
    )
    config_json = Column(
        Text, nullable=False, doc="The full effective pipeline config, as JSON."
    )
    updated_at = Column(REAL, nullable=False, doc="Unix time the config was last set.")
