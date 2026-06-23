"""
Database Models for Resume Screening System
============================================
Contains SQLAlchemy models for Users, Resumes, and Predictions
"""

from flask_sqlalchemy import SQLAlchemy
from datetime import datetime
from werkzeug.security import generate_password_hash, check_password_hash

db = SQLAlchemy()


class User(db.Model):
    """
    User model for authentication
    Supports two roles: 'admin' and 'hr'
    """
    __tablename__ = 'users'
    
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(20), nullable=False)  # 'admin' or 'hr'
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationship with resumes
    resumes = db.relationship('Resume', backref='uploader', lazy=True)
    
    def set_password(self, password):
        """Hash and set the user password"""
        self.password_hash = generate_password_hash(password)
    
    def check_password(self, password):
        """Verify the user password"""
        return check_password_hash(self.password_hash, password)
    
    def is_admin(self):
        """Check if user is admin"""
        return self.role == 'admin'
    
    def is_hr(self):
        """Check if user is HR"""
        return self.role == 'hr'
    
    def __repr__(self):
        return f'<User {self.username} - {self.role}>'


class Resume(db.Model):
    """
    Resume model for storing uploaded resumes
    """
    __tablename__ = 'resumes'
    
    id = db.Column(db.Integer, primary_key=True)
    filename = db.Column(db.String(255), nullable=False)
    original_filename = db.Column(db.String(255), nullable=False)
    content = db.Column(db.Text, nullable=False)  # Extracted text content
    file_path = db.Column(db.String(500), nullable=True)  # Path to uploaded file
    uploaded_by = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    uploaded_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationship with predictions
    predictions = db.relationship('Prediction', backref='resume', lazy=True, cascade='all, delete-orphan')
    
    def __repr__(self):
        return f'<Resume {self.original_filename}>'


class Prediction(db.Model):
    """
    Prediction model for storing ML predictions
    Stores predicted roles with scores and detected skills
    """
    __tablename__ = 'predictions'
    
    id = db.Column(db.Integer, primary_key=True)
    resume_id = db.Column(db.Integer, db.ForeignKey('resumes.id'), nullable=False)
    role = db.Column(db.String(100), nullable=False)  # Predicted job role
    score = db.Column(db.Float, nullable=False)  # Suitability percentage (0-100)
    skills_detected = db.Column(db.Text, nullable=True)  # JSON string of detected skills
    skills_missing = db.Column(db.Text, nullable=True)  # JSON string of missing skills
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    def __repr__(self):
        return f'<Prediction {self.role} - {self.score}%>'


def init_db(app):
    """
    Initialize the database with the Flask app
    Creates all tables and adds default admin user if not exists
    """
    db.init_app(app)
    
    with app.app_context():
        # Create all tables
        db.create_all()
        
        # Create default admin user if not exists
        if not User.query.filter_by(username='admin').first():
            admin = User(username='admin', role='admin')
            admin.set_password('admin123')
            db.session.add(admin)
            db.session.commit()
            print("Default admin user created: username='admin', password='admin123'")
        
        # Create default HR user if not exists
        if not User.query.filter_by(username='hr').first():
            hr = User(username='hr', role='hr')
            hr.set_password('hr123')
            db.session.add(hr)
            db.session.commit()
            print("Default HR user created: username='hr', password='hr123'")
