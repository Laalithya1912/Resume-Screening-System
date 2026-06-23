"""
Machine Learning Model for Resume Screening and Ranking
========================================================
This module handles:
- Text extraction from resumes (PDF and text files)
- TF-IDF feature extraction
- Multi-class classification for job role prediction
- Skills extraction using keyword matching
- Cosine similarity for ranking
"""

import re
import json
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


# Job roles supported by the system
JOB_ROLES = [
    'Data Scientist',
    'Web Developer',
    'Mobile App Developer',
    'Machine Learning Engineer',
    'DevOps Engineer',
    'UI/UX Designer',
    'Project Manager',
    'Business Analyst',
    'Cloud Architect',
    'Cybersecurity Analyst'
]

# Skills dictionary for each job role
ROLE_SKILLS = {
    'Data Scientist': [
        'python', 'r', 'sql', 'machine learning', 'deep learning', 'tensorflow', 
        'pytorch', 'pandas', 'numpy', 'scikit-learn', 'statistics', 'data visualization',
        'matplotlib', 'seaborn', 'tableau', 'power bi', 'big data', 'spark', 'hadoop',
        'data mining', 'regression', 'classification', 'clustering', 'nlp', 'computer vision'
    ],
    'Web Developer': [
        'html', 'css', 'javascript', 'react', 'angular', 'vue', 'node.js', 'express',
        'django', 'flask', 'php', 'laravel', 'bootstrap', 'jquery', 'typescript',
        'webpack', 'git', 'rest api', 'graphql', 'mongodb', 'mysql', 'postgresql',
        'responsive design', 'sass', 'less', 'npm', 'docker'
    ],
    'Mobile App Developer': [
        'android', 'ios', 'swift', 'kotlin', 'java', 'react native', 'flutter',
        'dart', 'objective-c', 'xcode', 'android studio', 'firebase', 'mobile ui',
        'app store', 'google play', 'mobile testing', 'rest api integration',
        'sqlite', 'realm', 'push notifications', 'geolocation'
    ],
    'Machine Learning Engineer': [
        'python', 'tensorflow', 'pytorch', 'keras', 'scikit-learn', 'mlops',
        'docker', 'kubernetes', 'aws', 'gcp', 'azure', 'model deployment',
        'feature engineering', 'hyperparameter tuning', 'neural networks',
        'computer vision', 'nlp', 'reinforcement learning', 'cuda', 'gpu',
        'distributed computing', 'apache spark', 'kafka'
    ],
    'DevOps Engineer': [
        'docker', 'kubernetes', 'jenkins', 'gitlab ci', 'github actions', 'aws',
        'azure', 'gcp', 'terraform', 'ansible', 'puppet', 'chef', 'linux',
        'bash', 'python', 'git', 'ci/cd', 'monitoring', 'prometheus', 'grafana',
        'nginx', 'apache', 'load balancing', 'networking', 'security'
    ],
    'UI/UX Designer': [
        'figma', 'sketch', 'adobe xd', 'photoshop', 'illustrator', 'user research',
        'wireframing', 'prototyping', 'usability testing', 'interaction design',
        'visual design', 'design systems', 'typography', 'color theory',
        'responsive design', 'mobile design', 'accessibility', 'html', 'css',
        'design thinking', 'user personas', 'journey mapping'
    ],
    'Project Manager': [
        'agile', 'scrum', 'kanban', 'waterfall', 'jira', 'confluence', 'trello',
        'asana', 'microsoft project', 'risk management', 'stakeholder management',
        'budgeting', 'resource allocation', 'timeline management', 'pmp', 'prince2',
        'leadership', 'communication', 'negotiation', 'conflict resolution',
        'project planning', 'status reporting'
    ],
    'Business Analyst': [
        'sql', 'excel', 'power bi', 'tableau', 'data analysis', 'requirements gathering',
        'process modeling', 'uml', 'bpmn', 'stakeholder analysis', 'gap analysis',
        'user stories', 'use cases', 'business process improvement', 'erp', 'crm',
        'documentation', 'presentation', 'communication', 'critical thinking'
    ],
    'Cloud Architect': [
        'aws', 'azure', 'gcp', 'cloudformation', 'terraform', 'kubernetes', 'docker',
        'microservices', 'serverless', 'lambda', 'ec2', 's3', 'vpc', 'iam',
        'load balancing', 'auto scaling', 'disaster recovery', 'cost optimization',
        'security', 'compliance', 'networking', 'linux', 'python'
    ],
    'Cybersecurity Analyst': [
        'network security', 'firewall', 'ids', 'ips', 'siem', 'splunk', 'vulnerability assessment',
        'penetration testing', 'ethical hacking', 'incident response', 'forensics',
        'malware analysis', 'cryptography', 'ssl', 'vpn', 'compliance', 'gdpr',
        'iso 27001', 'soc', 'nist', 'risk assessment', 'security audit'
    ]
}


class ResumeScreeningModel:
    """
    Main class for resume screening and ranking
    Uses TF-IDF + Logistic Regression for classification
    """
    
    def __init__(self):
        self.vectorizer = None
        self.classifier = None
        self.is_trained = False
        self.model_path = 'model_data'
        self._ensure_model_data()
    
    def _ensure_model_data(self):
        """Create model data directory if not exists"""
        if not os.path.exists(self.model_path):
            os.makedirs(self.model_path)
    
    def _clean_text(self, text):
        """
        Clean and preprocess text
        - Convert to lowercase
        - Remove special characters
        - Remove extra whitespace
        """
        # Convert to lowercase
        text = text.lower()
        # Remove special characters but keep spaces
        text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
        # Remove extra whitespace
        text = ' '.join(text.split())
        return text
    
    def _generate_training_data(self):
        """
        Generate synthetic training data based on role skills
        This creates sample resumes for each job role
        """
        training_texts = []
        training_labels = []
        
        for role, skills in ROLE_SKILLS.items():
            # Generate multiple variations for each role
            for i in range(10):
                # Create a synthetic resume text
                text = f"""
                Professional with experience in {', '.join(skills[:5])}.
                Skills include {', '.join(skills[5:10] if len(skills) > 5 else skills[:3])}.
                Worked on projects involving {', '.join(skills[10:15] if len(skills) > 10 else skills[:4])}.
                Proficient in {skills[0]} and {skills[1] if len(skills) > 1 else skills[0]}.
                Additional expertise: {', '.join(skills[2:6] if len(skills) > 2 else skills)}.
                """
                training_texts.append(self._clean_text(text))
                training_labels.append(role)
        
        return training_texts, training_labels
    
    def train(self):
        """
        Train the model with synthetic data
        Uses TF-IDF for feature extraction and Logistic Regression for classification
        """
        # Generate training data
        texts, labels = self._generate_training_data()
        
        # Initialize TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=1,
            max_df=0.95
        )
        
        # Fit and transform training data
        X = self.vectorizer.fit_transform(texts)
        
        # Initialize and train classifier
        self.classifier = OneVsRestClassifier(
            LogisticRegression(max_iter=1000, random_state=42)
        )
        self.classifier.fit(X, labels)
        
        self.is_trained = True
        self.save_model()
        print("Model trained successfully!")
    
    def save_model(self):
        """Save trained model to disk"""
        if self.is_trained:
            with open(os.path.join(self.model_path, 'vectorizer.pkl'), 'wb') as f:
                pickle.dump(self.vectorizer, f)
            with open(os.path.join(self.model_path, 'classifier.pkl'), 'wb') as f:
                pickle.dump(self.classifier, f)
    
    def load_model(self):
        """Load trained model from disk"""
        try:
            with open(os.path.join(self.model_path, 'vectorizer.pkl'), 'rb') as f:
                self.vectorizer = pickle.load(f)
            with open(os.path.join(self.model_path, 'classifier.pkl'), 'rb') as f:
                self.classifier = pickle.load(f)
            self.is_trained = True
            return True
        except FileNotFoundError:
            return False
    
    def predict_roles(self, resume_text, top_n=5):
        """
        Predict suitable job roles for a resume
        Returns top N roles with probability scores
        
        Args:
            resume_text: Extracted text from resume
            top_n: Number of top roles to return
            
        Returns:
            List of tuples (role, score_percentage)
        """
        if not self.is_trained:
            if not self.load_model():
                self.train()
        
        # Clean the resume text
        cleaned_text = self._clean_text(resume_text)
        
        # Transform text to features
        X = self.vectorizer.transform([cleaned_text])
        
        # Get prediction probabilities
        probabilities = self.classifier.predict_proba(X)[0]
        
        # Get class labels
        classes = self.classifier.classes_
        
        # Sort by probability and get top N
        role_scores = list(zip(classes, probabilities))
        role_scores.sort(key=lambda x: x[1], reverse=True)
        
        # Convert to percentage and return top N
        results = [(role, round(score * 100, 2)) for role, score in role_scores[:top_n]]
        
        return results
    
    def extract_skills(self, resume_text):
        """
        Extract skills from resume text using keyword matching
        
        Args:
            resume_text: Extracted text from resume
            
        Returns:
            Dictionary with role as key and list of detected skills as value
        """
        cleaned_text = self._clean_text(resume_text)
        words = set(cleaned_text.split())
        
        detected_skills = {}
        
        for role, skills in ROLE_SKILLS.items():
            found_skills = []
            for skill in skills:
                # Check if skill appears in resume
                skill_clean = skill.lower().replace(' ', '')
                text_clean = cleaned_text.replace(' ', '')
                if skill_clean in text_clean or skill in cleaned_text:
                    found_skills.append(skill)
            detected_skills[role] = found_skills
        
        return detected_skills
    
    def get_missing_skills(self, detected_skills, role):
        """
        Get missing skills for a specific role
        
        Args:
            detected_skills: Dictionary of detected skills for all roles
            role: Specific job role
            
        Returns:
            List of missing skills
        """
        if role not in ROLE_SKILLS:
            return []
        
        required_skills = set(ROLE_SKILLS[role])
        found_skills = set(detected_skills.get(role, []))
        
        missing = list(required_skills - found_skills)
        return missing[:5]  # Return top 5 missing skills
    
    def calculate_similarity_score(self, resume_text, target_role):
        """
        Calculate cosine similarity between resume and target role
        
        Args:
            resume_text: Extracted text from resume
            target_role: Target job role
            
        Returns:
            Similarity score (0-100)
        """
        if not self.is_trained:
            if not self.load_model():
                self.train()
        
        # Clean resume text
        cleaned_resume = self._clean_text(resume_text)
        
        # Create role description from skills
        role_description = ' '.join(ROLE_SKILLS.get(target_role, []))
        
        # Transform both texts
        texts = [cleaned_resume, role_description]
        X = self.vectorizer.transform(texts)
        
        # Calculate cosine similarity
        similarity = cosine_similarity(X[0:1], X[1:2])[0][0]
        
        return round(similarity * 100, 2)
    
    def analyze_resume(self, resume_text):
        """
        Complete analysis of a resume
        
        Args:
            resume_text: Extracted text from resume
            
        Returns:
            Dictionary with predictions, detected skills, and missing skills
        """
        # Get role predictions
        predictions = self.predict_roles(resume_text, top_n=5)
        
        # Extract skills
        detected_skills = self.extract_skills(resume_text)
        
        # Get missing skills for top predicted roles
        missing_skills = {}
        for role, score in predictions[:3]:  # Top 3 roles
            missing = self.get_missing_skills(detected_skills, role)
            missing_skills[role] = missing
        
        return {
            'predictions': predictions,
            'detected_skills': detected_skills,
            'missing_skills': missing_skills
        }
    
    def rank_candidates(self, resumes_data, target_role):
        """
        Rank candidates for a specific job role
        
        Args:
            resumes_data: List of tuples (resume_id, resume_text, candidate_name)
            target_role: Target job role for ranking
            
        Returns:
            List of tuples (resume_id, candidate_name, score) sorted by score
        """
        rankings = []
        
        for resume_id, resume_text, candidate_name in resumes_data:
            score = self.calculate_similarity_score(resume_text, target_role)
            rankings.append((resume_id, candidate_name, score))
        
        # Sort by score (descending)
        rankings.sort(key=lambda x: x[2], reverse=True)
        
        return rankings


# Global model instance
model = ResumeScreeningModel()


def extract_text_from_file(file_path):
    """
    Extract text from uploaded file (PDF or text)
    
    Args:
        file_path: Path to the uploaded file
        
    Returns:
        Extracted text string
    """
    try:
        if file_path.endswith('.pdf'):
            # Try to import PyPDF2 for PDF extraction
            try:
                import PyPDF2
                with open(file_path, 'rb') as f:
                    pdf_reader = PyPDF2.PdfReader(f)
                    text = ''
                    for page in pdf_reader.pages:
                        text += page.extract_text() + '\n'
                    return text
            except ImportError:
                # Fallback: return error message
                return "PDF extraction requires PyPDF2. Please install it with: pip install PyPDF2"
        else:
            # Read text file
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                return f.read()
    except Exception as e:
        return f"Error extracting text: {str(e)}"


# Initialize model on module import
if not model.load_model():
    model.train()
