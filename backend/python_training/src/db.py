import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.ext.declarative import declarative_base

Base = declarative_base()

def get_engine(db_path=None):
    if db_path is None:
        db_path = os.getenv('SYNTHECHO_DB_PATH', 'training_jobs.db')
    return create_engine(f'sqlite:///{db_path}')

def get_session(db_path=None):
    engine = get_engine(db_path)
    Base.metadata.create_all(engine) # Create tables if they don't exist
    Session = sessionmaker(bind=engine)
    return Session()
