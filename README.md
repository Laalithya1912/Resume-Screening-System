# Resume-Screening-System
This project is a Machine Learning–based AI Resume Screening and Ranking Web Application built using Flask. It helps HR professionals automate the process of analyzing resumes, predicting suitable job roles, and ranking candidates efficiently.
The system reduces manual effort in recruitment by intelligently evaluating resumes based on skills, experience, and job requirements.

🚀 Features
🔐 Authentication System
User Registration & Login
Role-based access:
Admin
HR
👨‍💼 Admin Dashboard
View all uploaded resumes
Delete resumes from the system
Automatic re-ranking of candidates after deletion
👩‍💻 HR Dashboard

HR users have access to two main functionalities:

1️⃣ Resume Screening
Upload resumes (PDF/DOCX)
AI predicts:
Suitable job roles
Multiple role matching with percentage scores
Provides:
Explanation of predictions (based on detected skills)
Suggestions for improvement (skills to learn for better fit)
2️⃣ Resume Ranking
View candidates filtered by selected job role
Automatically ranks candidates based on:
Skill relevance
Experience
Matching score
Helps HR select the best candidate easily
🧠 Machine Learning Approach

The system uses NLP and classification algorithms such as:

TF-IDF (Text Vectorization)
Cosine Similarity
Logistic Regression / Naive Bayes / SVM (for role prediction)
Workflow:
Extract text from resume
Preprocess text (cleaning, tokenization)
Feature extraction using TF-IDF
Predict job roles
Assign matching percentages
Rank candidates based on scores
🗄️ Database Design

Suggested database: SQLite / MySQL

Tables:
Users
id, username, password, role
Resumes
id, user_id, file_path, extracted_text
Predictions
resume_id, role, score
Rankings
role, resume_id, rank
🌐 Tech Stack
Frontend: HTML, CSS (embedded), JavaScript (animations)
Backend: Flask (Python)
Machine Learning: Scikit-learn, NLP
Database: SQLite / MySQL
🎯 Key Highlights
Real-world HR workflow simulation
AI-based decision making
Dynamic ranking system
Clean UI with animations
Role-based dashboards
Separate pages for:
Screening
Ranking
🔄 System Flow
User registers & logs in
HR uploads resume
AI predicts job roles & scores
HR views screening results
HR checks ranking page for candidate comparison
Admin can delete resumes → system re-ranks automatically
📈 Future Enhancements
Deep Learning models (BERT for better NLP)
Resume parsing with more accuracy
Interview scheduling module
Email notifications
Dashboard analytics
🧪 Use Case

This system can be used by:

HR teams
Recruitment agencies
Hiring platforms
College placement cells
📌 Conclusion

This project demonstrates how Machine Learning + Web Development can solve real-world recruitment challenges by automating resume screening and improving hiring efficiency.
