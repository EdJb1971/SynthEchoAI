from sqlalchemy import Column, Integer, String, DateTime, Text
from sqlalchemy.sql import func
from .db import Base

# STORY-210: Define a basic SQLAlchemy model for TrainingJob
class TrainingJob(Base):
    __tablename__ = 'training_jobs'

    id = Column(Integer, primary_key=True)
    name = Column(String, nullable=False)
    status = Column(String, default='CREATED') # CREATED, RUNNING, PAUSED, COMPLETED, FAILED
    start_time = Column(DateTime(timezone=True), server_default=func.now())
    end_time = Column(DateTime(timezone=True), nullable=True)
    config_path = Column(String, nullable=True)
    checkpoint_path = Column(String, nullable=True)
    logs = Column(Text, nullable=True)

    def __repr__(self):
        return f"<TrainingJob(id={self.id}, name='{self.name}', status='{self.status}')>"
