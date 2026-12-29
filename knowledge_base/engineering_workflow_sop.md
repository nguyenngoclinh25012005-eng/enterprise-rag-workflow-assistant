# Project Workflow & Code Review Standards (SOP-ENG-03)

## Agile Sprint & Daily Standup
- Engineering and AI teams work in 2-week sprints managed via the internal Task Management System.
- Daily updates must include three items: Completed yesterday, Planned today, and Blockers.
- Interns follow a structured training roadmap: Week 1-2 Foundations & Codebase Onboarding, Week 3-4 Feature Implementation & Unit Testing, Week 5+ Production Integration.

## Git Branching & Pull Request Rules
- Never push directly to the `main` branch. Use feature branches named `feature/<short-description>` or `fix/<issue-id>`.
- Every Pull Request (PR) requires clean unit tests, type annotations, docstrings, and at least 1 reviewer approval before merging.
- AI and RAG services must log retrieval confidence scores and cite internal SOP document names to prevent hallucinated answers.
