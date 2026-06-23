"""
AI-Based Resume Screening & Ranking System
===========================================
Flask Backend Application

This application provides:
- User authentication (Admin and HR roles)
- Resume upload and text extraction
- ML-based job role prediction
- Candidate ranking by role
- Admin dashboard for managing resumes
"""

import os
import json
import secrets
from datetime import datetime
from functools import wraps

from flask import Flask, render_template, request, redirect, url_for, flash, session, jsonify
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash

# Import models and ML module
from models import db, User, Resume, Prediction, init_db
from ml_model import model, extract_text_from_file, JOB_ROLES

# Flask application configuration
app = Flask(__name__)
app.secret_key = secrets.token_hex(16)

# Database configuration
basedir = os.path.abspath(os.path.dirname(__file__))
app.config['SQLALCHEMY_DATABASE_URI'] = f'sqlite:///{os.path.join(basedir, "resume_screening.db")}'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# File upload configuration
app.config['UPLOAD_FOLDER'] = os.path.join(basedir, 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
ALLOWED_EXTENSIONS = {'txt', 'pdf', 'doc', 'docx'}

# Initialize database
init_db(app)

# Register custom Jinja2 filters
@app.template_filter('fromjson')
def fromjson_filter(value):
    """Parse JSON string to Python object"""
    if value is None:
        return []
    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return []


# ==================== HELPER FUNCTIONS ====================

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def login_required(f):
    """Decorator to require login for routes"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please login to access this page.', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function


def admin_required(f):
    """Decorator to require admin role for routes"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please login to access this page.', 'warning')
            return redirect(url_for('login'))
        user = User.query.get(session['user_id'])
        if not user or not user.is_admin():
            flash('Admin access required.', 'danger')
            return redirect(url_for('dashboard'))
        return f(*args, **kwargs)
    return decorated_function


def hr_required(f):
    """Decorator to require HR role for routes"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please login to access this page.', 'warning')
            return redirect(url_for('login'))
        user = User.query.get(session['user_id'])
        if not user or not user.is_hr():
            flash('HR access required.', 'danger')
            return redirect(url_for('dashboard'))
        return f(*args, **kwargs)
    return decorated_function


def get_current_user():
    """Get current logged in user"""
    if 'user_id' in session:
        return User.query.get(session['user_id'])
    return None


def re_rank_all_resumes():
    """
    Re-rank all resumes after a resume is deleted
    This updates all predictions in the database
    """
    resumes = Resume.query.all()
    
    # Clear existing predictions
    Prediction.query.delete()
    db.session.commit()
    
    # Re-analyze all resumes
    for resume in resumes:
        try:
            analysis = model.analyze_resume(resume.content)
            
            # Save predictions
            for role, score in analysis['predictions']:
                detected_skills = json.dumps(analysis['detected_skills'].get(role, []))
                missing_skills = json.dumps(analysis['missing_skills'].get(role, []))
                
                prediction = Prediction(
                    resume_id=resume.id,
                    role=role,
                    score=score,
                    skills_detected=detected_skills,
                    skills_missing=missing_skills
                )
                db.session.add(prediction)
            
            db.session.commit()
        except Exception as e:
            print(f"Error re-ranking resume {resume.id}: {e}")
            db.session.rollback()


# ==================== AUTHENTICATION ROUTES ====================

@app.route('/')
def index():
    """Redirect to login or dashboard"""
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))


@app.route('/register', methods=['GET', 'POST'])
def register():
    """User registration page"""
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        confirm_password = request.form.get('confirm_password', '')
        role = request.form.get('role', 'hr')
        
        # Validation
        if not username or not password:
            flash('Username and password are required.', 'danger')
            return redirect(url_for('register'))
        
        if password != confirm_password:
            flash('Passwords do not match.', 'danger')
            return redirect(url_for('register'))
        
        if len(password) < 6:
            flash('Password must be at least 6 characters long.', 'danger')
            return redirect(url_for('register'))
        
        # Check if username exists
        if User.query.filter_by(username=username).first():
            flash('Username already exists.', 'danger')
            return redirect(url_for('register'))
        
        # Create new user
        try:
            new_user = User(username=username, role=role)
            new_user.set_password(password)
            db.session.add(new_user)
            db.session.commit()
            flash('Registration successful! Please login.', 'success')
            return redirect(url_for('login'))
        except Exception as e:
            db.session.rollback()
            flash('Error creating account. Please try again.', 'danger')
            return redirect(url_for('register'))
    
    return render_template('register.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    """User login page"""
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        
        if not username or not password:
            flash('Please enter both username and password.', 'danger')
            return redirect(url_for('login'))
        
        # Find user
        user = User.query.filter_by(username=username).first()
        
        if user and user.check_password(password):
            session['user_id'] = user.id
            session['username'] = user.username
            session['role'] = user.role
            flash(f'Welcome, {user.username}!', 'success')
            
            # Redirect based on role
            if user.is_admin():
                return redirect(url_for('admin_dashboard'))
            else:
                return redirect(url_for('hr_dashboard'))
        else:
            flash('Invalid username or password.', 'danger')
            return redirect(url_for('login'))
    
    return render_template('login.html')


@app.route('/logout')
def logout():
    """User logout"""
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('login'))


# ==================== DASHBOARD ROUTES ====================

@app.route('/dashboard')
@login_required
def dashboard():
    """Redirect to appropriate dashboard based on role"""
    user = get_current_user()
    if user.is_admin():
        return redirect(url_for('admin_dashboard'))
    else:
        return redirect(url_for('hr_dashboard'))


@app.route('/admin')
@admin_required
def admin_dashboard():
    """Admin dashboard - view all resumes"""
    resumes = Resume.query.order_by(Resume.uploaded_at.desc()).all()
    
    # Get predictions for each resume
    resume_data = []
    for resume in resumes:
        predictions = Prediction.query.filter_by(resume_id=resume.id).order_by(Prediction.score.desc()).all()
        resume_data.append({
            'resume': resume,
            'predictions': predictions,
            'uploader': resume.uploader
        })
    
    return render_template('dashboard_admin.html', resume_data=resume_data)


@app.route('/hr')
@hr_required
def hr_dashboard():
    """HR dashboard - main menu"""
    return render_template('dashboard_hr.html')


# ==================== RESUME SCREENING ROUTES ====================

@app.route('/screening', methods=['GET', 'POST'])
@hr_required
def screening():
    """Resume screening page - upload and analyze resumes"""
    if request.method == 'POST':
        # Check if file was uploaded
        if 'resume' not in request.files:
            flash('No file selected.', 'danger')
            return redirect(url_for('screening'))
        
        file = request.files['resume']
        
        if file.filename == '':
            flash('No file selected.', 'danger')
            return redirect(url_for('screening'))
        
        if file and allowed_file(file.filename):
            try:
                # Save file
                original_filename = secure_filename(file.filename)
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                filename = f"{timestamp}_{original_filename}"
                file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(file_path)
                
                # Extract text from file
                resume_text = extract_text_from_file(file_path)
                
                if resume_text.startswith('Error') or resume_text.startswith('PDF'):
                    flash(resume_text, 'danger')
                    os.remove(file_path)
                    return redirect(url_for('screening'))
                
                # Save resume to database
                user = get_current_user()
                new_resume = Resume(
                    filename=filename,
                    original_filename=original_filename,
                    content=resume_text,
                    file_path=file_path,
                    uploaded_by=user.id
                )
                db.session.add(new_resume)
                db.session.commit()
                
                # Analyze resume with ML model
                analysis = model.analyze_resume(resume_text)
                
                # Save predictions to database
                for role, score in analysis['predictions']:
                    detected_skills = json.dumps(analysis['detected_skills'].get(role, []))
                    missing_skills = json.dumps(analysis['missing_skills'].get(role, []))
                    
                    prediction = Prediction(
                        resume_id=new_resume.id,
                        role=role,
                        score=score,
                        skills_detected=detected_skills,
                        skills_missing=missing_skills
                    )
                    db.session.add(prediction)
                
                db.session.commit()
                
                # Store analysis in session for display
                session['last_analysis'] = {
                    'resume_id': new_resume.id,
                    'filename': original_filename,
                    'predictions': analysis['predictions'],
                    'detected_skills': analysis['detected_skills'],
                    'missing_skills': analysis['missing_skills']
                }
                
                flash('Resume analyzed successfully!', 'success')
                return redirect(url_for('screening_results'))
                
            except Exception as e:
                db.session.rollback()
                flash(f'Error processing resume: {str(e)}', 'danger')
                return redirect(url_for('screening'))
        else:
            flash('Invalid file type. Allowed: txt, pdf, doc, docx', 'danger')
            return redirect(url_for('screening'))
    
    return render_template('screening.html')


@app.route('/screening/results')
@hr_required
def screening_results():
    """Display screening results"""
    analysis = session.get('last_analysis')
    if not analysis:
        flash('No analysis results found. Please upload a resume first.', 'warning')
        return redirect(url_for('screening'))
    
    return render_template('screening_results.html', analysis=analysis)


# ==================== RESUME RANKING ROUTES ====================

@app.route('/ranking')
@hr_required
def ranking():
    """Resume ranking page - view ranked candidates by role"""
    selected_role = request.args.get('role', JOB_ROLES[0])
    
    # Get all predictions for selected role, ordered by score
    predictions = Prediction.query.filter_by(role=selected_role).order_by(Prediction.score.desc()).all()
    
    # Format ranking data
    rankings = []
    for idx, pred in enumerate(predictions, 1):
        resume = Resume.query.get(pred.resume_id)
        if resume:
            detected = json.loads(pred.skills_detected) if pred.skills_detected else []
            rankings.append({
                'rank': idx,
                'resume_id': resume.id,
                'candidate': resume.original_filename.replace('.pdf', '').replace('.txt', '').replace('.doc', '').replace('.docx', ''),
                'filename': resume.original_filename,
                'score': pred.score,
                'skills_detected': detected,
                'uploaded_at': resume.uploaded_at
            })
    
    return render_template('ranking.html', 
                         rankings=rankings, 
                         roles=JOB_ROLES, 
                         selected_role=selected_role)


# ==================== ADMIN ROUTES ====================

@app.route('/delete/<int:resume_id>', methods=['POST'])
@admin_required
def delete_resume(resume_id):
    """Delete a resume and re-rank all remaining resumes"""
    try:
        resume = Resume.query.get_or_404(resume_id)
        
        # Delete associated file
        if resume.file_path and os.path.exists(resume.file_path):
            os.remove(resume.file_path)
        
        # Delete from database (cascade will delete predictions)
        db.session.delete(resume)
        db.session.commit()
        
        # Re-rank all remaining resumes
        re_rank_all_resumes()
        
        flash('Resume deleted successfully. Rankings have been updated.', 'success')
    except Exception as e:
        db.session.rollback()
        flash(f'Error deleting resume: {str(e)}', 'danger')
    
    return redirect(url_for('admin_dashboard'))


# ==================== API ROUTES ====================

@app.route('/api/roles')
def get_roles():
    """API endpoint to get all job roles"""
    return jsonify({'roles': JOB_ROLES})


@app.route('/api/stats')
@login_required
def get_stats():
    """API endpoint to get system statistics"""
    total_resumes = Resume.query.count()
    total_predictions = Prediction.query.count()
    total_users = User.query.count()
    
    # Get role distribution
    role_stats = {}
    for role in JOB_ROLES:
        count = Prediction.query.filter_by(role=role).count()
        role_stats[role] = count
    
    return jsonify({
        'total_resumes': total_resumes,
        'total_predictions': total_predictions,
        'total_users': total_users,
        'role_distribution': role_stats
    })


# ==================== ERROR HANDLERS ====================

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return render_template('error.html', error_code=404, error_message='Page not found'), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    db.session.rollback()
    return render_template('error.html', error_code=500, error_message='Internal server error'), 500


# ==================== MAIN ====================

if __name__ == '__main__':
    print("=" * 60)
    print("AI-Based Resume Screening & Ranking System")
    print("=" * 60)
    print("Default credentials:")
    print("  Admin: username='admin', password='admin123'")
    print("  HR:    username='hr', password='hr123'")
    print("=" * 60)
    app.run(debug=True, host='0.0.0.0', port=5000)
