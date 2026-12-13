#!/usr/bin/env python3
"""Writes the manuscript from the result files (run run_all.py and make_paper_figures.py first).
Every number in the text is read from results_paper/; nothing is typed by hand.
Output: results_paper/Human-AI_Hiring_Simulation_Paper.docx"""
import runpy
runpy.run_path("paper_part4.py")
