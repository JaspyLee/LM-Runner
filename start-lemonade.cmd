@echo off
rem Starts the Lemonade server (portable build) for GGUF models that Gufo cannot run, such as LFM2 and Ornith.
rem   API (OpenAI-style):  http://127.0.0.1:13305/api/v1     (this PC only; Gufo stays on 8080)
rem   Settings: D:\LocalAI\lemonade-data\config\config.json  (llama.cpp on Vulkan, models in D:\LocalAI\lemonade-data\models)
rem   Command line:  D:\LocalAI\lemonade\lemonade-embeddable-2026.47.1-windows-x64\lemonade.exe  (pull, run, chat, list ...)
rem Only one big model fits at a time: stop Flash-Next (LM-Runner, Exit) before loading a large model here.
start "Lemonade server" /min "D:\LocalAI\lemonade\lemonade-embeddable-2026.47.1-windows-x64\lemond.exe" "D:\LocalAI\lemonade-data\cache" "D:\LocalAI\lemonade-data\config" --no-broadcast
