import cv2
import numpy as np
import joblib
import tkinter as tk
from PIL import Image, ImageTk
import threading
import time
from app.preprocessing import process_frame_pipeline
from app.features import extract_and_predict
from app.model import HybridWordPredictor, TrieWordPredictor, NGramWordPredictor, TrieNode


def get_word_suggestions(typed_chars, hybrid_predictor, num_suggestions=3):
    if not typed_chars or not hybrid_predictor:
        return []

    try:
        suggestions = hybrid_predictor.get_suggestions(typed_chars, num_suggestions)
        return suggestions if suggestions else []
    except Exception as e:
        print(f"ERROR getting suggestions for '{typed_chars}': {e}")
        return []


class SignLanguageApp:
    def __init__(self, root):
        self.root = root
        self.root.title("✋ Sign Language Recognition")
        self.root.geometry("900x700")
        
        # Color scheme
        self.PRIMARY_COLOR = "#1E90FF"
        self.SECONDARY_COLOR = "#00D4FF"
        self.ACCENT_COLOR = "#FF6B6B"
        self.BG_DARK = "#0F0F1E"
        self.BG_LIGHTER = "#1A1A2E"
        self.TEXT_PRIMARY = "#FFFFFF"
        self.TEXT_SECONDARY = "#B0B0B0"
        self.SUCCESS_COLOR = "#00FF41"
        
        self.root.configure(bg=self.BG_DARK)
        
        self.camera_index = 1
        self.cap = None
        self.running = False
        self.sentence = ""
        self.last_prediction = None
        self.last_confidence = None
        self.show_contours = False
        self.face_detected = False
        self.hand_detected = False
        self.current_frame = None
        self.current_word = ""
        self.suggestions = []
        
        # Capture variables
        self.capture_mode = False
        self.capture_frames_left = 0
        self.captured_data = []
        
        # Load models
        print("Loading models...")
        self.codebook = np.load("models/kmeans_codebook.npy")
        self.model = joblib.load("models/svm_hog_sift_best_model.pkl")
        self.sift = cv2.SIFT_create()
        from sklearn.neighbors import NearestNeighbors
        self.nn = NearestNeighbors(n_neighbors=1)
        self.nn.fit(self.codebook)

        # Load word prediction models
        try:
            self.hybrid_predictor = joblib.load("models/hybrid_word_predictor.pkl")
            print("Hybrid word predictor loaded successfully!")
        except Exception as e:
            print(f"Warning: Could not load hybrid predictor: {e}")
            self.hybrid_predictor = None

        print(f"Models loaded! Codebook: {len(self.codebook)} visual words")
        
        # Create GUI elements
        self.create_widgets()
        
        # Start camera
        self.start_camera()
        
        # Start GUI update loop
        self.update_gui()
        
    def create_widgets(self):
        """Create responsive GUI with text on separate line."""
        main_frame = tk.Frame(self.root, bg=self.BG_DARK)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)
        
        # Title
        title_label = tk.Label(main_frame, text="✋ Sign Language Recognition", 
                              font=("Segoe UI", 14, "bold"), 
                              fg=self.PRIMARY_COLOR, bg=self.BG_DARK)
        title_label.pack(fill=tk.X, pady=(0, 8))
        
        # Camera feed
        camera_frame = tk.Frame(main_frame, bg=self.BG_LIGHTER, relief=tk.SUNKEN, borderwidth=2)
        camera_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 8))
        
        self.camera_label = tk.Label(camera_frame, bg='#000000', width=480, height=320)
        self.camera_label.pack(fill=tk.BOTH, expand=True, padx=1, pady=1)
        
        # Detection indicators
        indicator_frame = tk.Frame(main_frame, bg=self.BG_DARK)
        indicator_frame.pack(fill=tk.X, pady=(0, 5))
        
        face_ind_frame = tk.Frame(indicator_frame, bg=self.BG_DARK)
        face_ind_frame.pack(side=tk.LEFT, padx=8)
        tk.Label(face_ind_frame, text="Face:", font=("Segoe UI", 8),
                fg=self.TEXT_SECONDARY, bg=self.BG_DARK).pack(side=tk.LEFT, padx=(0, 4))
        self.face_indicator = tk.Label(face_ind_frame, text="✗", font=("Segoe UI", 10, "bold"),
                                      fg=self.ACCENT_COLOR, bg=self.BG_DARK)
        self.face_indicator.pack(side=tk.LEFT)
        
        hand_ind_frame = tk.Frame(indicator_frame, bg=self.BG_DARK)
        hand_ind_frame.pack(side=tk.LEFT, padx=8)
        tk.Label(hand_ind_frame, text="Hand:", font=("Segoe UI", 8),
                fg=self.TEXT_SECONDARY, bg=self.BG_DARK).pack(side=tk.LEFT, padx=(0, 4))
        self.hand_indicator = tk.Label(hand_ind_frame, text="✗", font=("Segoe UI", 10, "bold"),
                                      fg=self.ACCENT_COLOR, bg=self.BG_DARK)
        self.hand_indicator.pack(side=tk.LEFT)
        
        contour_ind_frame = tk.Frame(indicator_frame, bg=self.BG_DARK)
        contour_ind_frame.pack(side=tk.LEFT, padx=8)
        tk.Label(contour_ind_frame, text="Contours:", font=("Segoe UI", 8),
                fg=self.TEXT_SECONDARY, bg=self.BG_DARK).pack(side=tk.LEFT, padx=(0, 4))
        self.contour_indicator = tk.Label(contour_ind_frame, text="OFF", font=("Segoe UI", 8, "bold"),
                                         fg=self.ACCENT_COLOR, bg=self.BG_DARK)
        self.contour_indicator.pack(side=tk.LEFT)
        
        # Word suggestions
        suggestions_frame = tk.Frame(main_frame, bg=self.BG_DARK)
        suggestions_frame.pack(fill=tk.X, pady=(0, 5))
        
        tk.Label(suggestions_frame, text="💡", 
                font=("Segoe UI", 9, "bold"),
                fg=self.SECONDARY_COLOR, bg=self.BG_DARK).pack(side=tk.LEFT, padx=(0, 5))
        
        self.suggestion_buttons = []
        for i in range(3):
            btn = tk.Button(suggestions_frame, text="---",
                          command=lambda idx=i: self.select_suggestion(idx),
                          font=("Segoe UI", 8, "bold"),
                          bg=self.BG_LIGHTER, fg=self.TEXT_PRIMARY,
                          activebackground=self.SECONDARY_COLOR,
                          activeforeground=self.BG_DARK,
                          padx=12, pady=4, cursor="hand2",
                          borderwidth=2, relief=tk.RAISED,
                          width=10, state=tk.DISABLED)
            btn.pack(side=tk.LEFT, padx=3)
            self.suggestion_buttons.append(btn)
        
        current_word_frame = tk.Frame(suggestions_frame, bg=self.BG_LIGHTER, relief=tk.SUNKEN, borderwidth=2)
        current_word_frame.pack(side=tk.LEFT, padx=10)
        tk.Label(current_word_frame, text="Typing:", font=("Segoe UI", 8),
                fg=self.TEXT_SECONDARY, bg=self.BG_LIGHTER).pack(side=tk.LEFT, padx=(4, 4))
        self.current_word_label = tk.Label(current_word_frame, text="",
                                          font=("Courier New", 11, "bold"),
                                          fg=self.SUCCESS_COLOR, bg=self.BG_LIGHTER,
                                          width=10, anchor=tk.W)
        self.current_word_label.pack(side=tk.LEFT, padx=(0, 4))
        
        text_label_title = tk.Label(main_frame, text="📝 Sentence", 
                                   font=("Segoe UI", 9, "bold"), 
                                   fg=self.PRIMARY_COLOR, bg=self.BG_DARK)
        text_label_title.pack(fill=tk.X, pady=(0, 3))
        
        text_frame = tk.Frame(main_frame, bg=self.BG_LIGHTER, relief=tk.SUNKEN, borderwidth=2, height=50)
        text_frame.pack(fill=tk.BOTH, expand=False, pady=(0, 8))
        text_frame.pack_propagate(False)
        
        self.text_display = tk.Text(text_frame, height=2, font=("Segoe UI", 10, "bold"), 
                                   bg='#1A1A2E', fg=self.TEXT_PRIMARY, 
                                   wrap=tk.WORD, insertbackground=self.PRIMARY_COLOR,
                                   borderwidth=0, padx=6, pady=4)
        self.text_display.pack(fill=tk.BOTH, expand=True)
        
        # Buttons
        button_frame = tk.Frame(main_frame, bg=self.BG_DARK, height=40)
        button_frame.pack(fill=tk.X, pady=(0, 5))
        button_frame.pack_propagate(False)
        
        left_buttons = tk.Frame(button_frame, bg=self.BG_DARK)
        left_buttons.pack(side=tk.LEFT, fill=tk.Y)
        
        self.capture_btn = tk.Button(left_buttons, text="📸 CAPTURE",
                                    command=self.trigger_capture,
                                    font=("Segoe UI", 8, "bold"),
                                    bg=self.PRIMARY_COLOR, fg=self.BG_DARK,
                                    activebackground=self.SECONDARY_COLOR,
                                    activeforeground=self.BG_DARK,
                                    padx=12, pady=6, cursor="hand2",
                                    borderwidth=0, relief=tk.FLAT)
        self.capture_btn.pack(side=tk.LEFT, padx=2)
        
        self.space_btn = tk.Button(left_buttons, text="⎵",
                                  command=self.add_space,
                                  font=("Segoe UI", 8, "bold"),
                                  bg="#4CAF50", fg="white",
                                  activebackground="#66BB6A",
                                  activeforeground=self.BG_DARK,
                                  padx=10, pady=6, cursor="hand2",
                                  borderwidth=2, relief=tk.RAISED)
        self.space_btn.pack(side=tk.LEFT, padx=2)
        
        self.delete_btn = tk.Button(left_buttons, text="🗑️",
                                   command=self.delete_last_word,
                                   font=("Segoe UI", 8, "bold"),
                                   bg=self.ACCENT_COLOR, fg="white",
                                   activebackground="#FF4444",
                                   activeforeground="white",
                                   padx=10, pady=6, cursor="hand2",
                                   borderwidth=2, relief=tk.RAISED)
        self.delete_btn.pack(side=tk.LEFT, padx=2)
        
        self.clear_btn = tk.Button(left_buttons, text="🔄",
                                  command=self.clear_all,
                                  font=("Segoe UI", 8, "bold"),
                                  bg="#FF9800", fg="white",
                                  activebackground="#FFB74D",
                                  activeforeground=self.BG_DARK,
                                  padx=10, pady=6, cursor="hand2",
                                  borderwidth=2, relief=tk.RAISED)
        self.clear_btn.pack(side=tk.LEFT, padx=2)
        
        self.contour_btn = tk.Button(left_buttons, text="👁️",
                                    command=self.toggle_contours,
                                    font=("Segoe UI", 8, "bold"),
                                    bg=self.BG_LIGHTER, fg=self.TEXT_PRIMARY,
                                    activebackground=self.PRIMARY_COLOR,
                                    activeforeground=self.BG_DARK,
                                    padx=10, pady=6, cursor="hand2",
                                    borderwidth=2, relief=tk.RAISED)
        self.contour_btn.pack(side=tk.LEFT, padx=2)
        
        self.status_label = tk.Label(button_frame, text="✓ Ready",
                                    font=("Segoe UI", 7),
                                    bg=self.BG_LIGHTER, fg=self.SUCCESS_COLOR,
                                    padx=8, pady=6, relief=tk.SUNKEN, borderwidth=2,
                                    anchor=tk.E, justify=tk.RIGHT)
        self.status_label.pack(side=tk.RIGHT, padx=2, fill=tk.X, expand=True)
        
    def start_camera(self):
        """Initialize camera and start video thread."""
        print(f"Attempting to open camera {self.camera_index}...")
        self.cap = cv2.VideoCapture(self.camera_index)
        
        if not self.cap.isOpened():
            print(f"Camera {self.camera_index} failed, trying default camera 0...")
            self.cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
        
        if not self.cap.isOpened():
            self.status_label.config(text="✗ Camera failed to open!", fg=self.ACCENT_COLOR)
            return
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        print("Camera opened successfully!")
        self.status_label.config(text="✓ Camera ready", fg=self.SUCCESS_COLOR)
        
        self.running = True
        self.camera_thread = threading.Thread(target=self.camera_loop, daemon=True)
        self.camera_thread.start()
        
    def camera_loop(self):
        """Continuously read frames and Handle Capture Requests safely."""
        while self.running:
            if self.cap is None or not self.cap.isOpened():
                break
                
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.1)
                continue
            
            try:
                # Process for Display
                output_frame, filtered_contours, faces = process_frame_pipeline(frame)
                
                self.face_detected = faces is not None
                self.hand_detected = len(filtered_contours) > 0
                
                # Handle CAPTURE REQUEST
                if self.capture_mode and self.capture_frames_left > 0:
                    if self.hand_detected:
                        largest = max(filtered_contours, key=cv2.contourArea)
                        x, y, w, h = cv2.boundingRect(largest)
                        
                        # Extract ROI from raw frame
                        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        hand_crop = gray[y:y+h, x:x+w]
                        hand_crop = cv2.resize(hand_crop, (50, 50))
                        
                        # Predict
                        pred, conf, _, _ = extract_and_predict(hand_crop, self.model, self.codebook, self.nn, self.sift)
                        if pred is not None:
                            self.captured_data.append((pred, conf if conf else 0.0))
                    
                    self.capture_frames_left -= 1
                    
                    # If capture sequence finished, trigger callback to Main Thread
                    if self.capture_frames_left == 0:
                        self.capture_mode = False
                        self.root.after(0, self.process_capture_results)

                # Draw visuals
                if self.show_contours and self.hand_detected:
                    colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)]
                    for idx, contour in enumerate(filtered_contours):
                        color = colors[idx % len(colors)]
                        cv2.drawContours(output_frame, [contour], -1, color, 2)
                        x, y, w, h = cv2.boundingRect(contour)
                        cv2.rectangle(output_frame, (x, y), (x + w, y + h), color, 2)
                
                # Draw capture status if capturing
                if self.capture_mode:
                    cv2.putText(output_frame, f"CAPTURING... {self.capture_frames_left}", (200, 240),
                               cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
                elif self.last_prediction:
                     cv2.putText(output_frame, f"Last: {self.last_prediction}", (15, 40),
                               cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                
                self.current_frame = output_frame
                
            except Exception as e:
                print(f"Error in camera loop: {e}")
            
            time.sleep(0.03)
        
        if self.cap:
            self.cap.release()
    
    def trigger_capture(self):
        """Start the capture sequence in the background thread."""
        if not self.running:
            return
        
        self.status_label.config(text="... Capturing ...", fg=self.SECONDARY_COLOR)
        self.captured_data = []
        self.capture_frames_left = 10
        self.capture_mode = True  
        
    def process_capture_results(self):
        """Runs on Main Thread after capture sequence is done."""
        if not self.captured_data:
            self.status_label.config(text="✗ No hand detected!", fg=self.ACCENT_COLOR)
            return
            
        # Vote logic
        best_prediction, best_confidence = max(self.captured_data, key=lambda x: x[1])
        vote_count = sum(1 for pred, _ in self.captured_data if pred == best_prediction)
        total_frames = len(self.captured_data)
        
        print(f"Result: {best_prediction} ({best_confidence:.1%}) - {vote_count}/{total_frames} votes")
        
        # Update App State
        char = best_prediction.lower() if len(best_prediction) == 1 else best_prediction[0].lower()
        self.current_word += char
        self.last_prediction = best_prediction
        self.last_confidence = best_confidence
        
        # Update UI
        self.current_word_label.config(text=self.current_word)
        self.update_suggestions()
        
        conf_text = f" ({best_confidence:.1%})"
        self.status_label.config(text=f"✓ {best_prediction}{conf_text} → '{self.current_word}'", 
                               fg=self.SUCCESS_COLOR)

    def update_gui(self):
        """Update GUI with current frame."""
        try:
            if self.face_detected:
                self.face_indicator.config(text="✓", fg=self.SUCCESS_COLOR)
            else:
                self.face_indicator.config(text="✗", fg=self.ACCENT_COLOR)
            
            if self.hand_detected:
                self.hand_indicator.config(text="✓", fg=self.SUCCESS_COLOR)
            else:
                self.hand_indicator.config(text="✗", fg=self.ACCENT_COLOR)
            
            if self.current_frame is not None:
                frame_rgb = cv2.cvtColor(self.current_frame, cv2.COLOR_BGR2RGB)
                frame_rgb = cv2.resize(frame_rgb, (480, 320))
                image = Image.fromarray(frame_rgb)
                photo = ImageTk.PhotoImage(image)
                self.camera_label.config(image=photo)
                self.camera_label.image = photo
        
        except Exception as e:
            print(f"Error updating GUI: {e}")
        
        if self.running:
            self.root.after(30, self.update_gui)

    def add_word(self, word):
        if self.sentence:
            self.sentence += " " + word
        else:
            self.sentence = word
        self.current_word = ""
        self.update_display()
        self.update_suggestions()
        self.current_word_label.config(text="")
    
    def add_space(self):
        if self.current_word:
            self.add_word(self.current_word)
            self.status_label.config(text=f"✓ Word '{self.current_word}' added", fg=self.SUCCESS_COLOR)
        elif self.sentence and not self.sentence.endswith(" "):
            self.sentence += " "
            self.update_display()
            self.status_label.config(text="⎵ Space added", fg=self.SUCCESS_COLOR)
    
    def delete_last_word(self):
        if self.current_word:
            self.current_word = self.current_word[:-1]
            self.current_word_label.config(text=self.current_word)
            self.update_suggestions()
            self.status_label.config(text="🗑️ Character deleted", fg=self.SUCCESS_COLOR)
        else:
            words = self.sentence.split()
            if words:
                words.pop()
                self.sentence = " ".join(words)
                self.update_display()
                self.status_label.config(text="🗑️ Word deleted", fg=self.SUCCESS_COLOR)
            else:
                self.status_label.config(text="Nothing to delete", fg=self.TEXT_SECONDARY)
    
    def clear_all(self):
        self.sentence = ""
        self.current_word = ""
        self.current_word_label.config(text="")
        self.update_display()
        self.update_suggestions()
        self.status_label.config(text="🔄 All cleared", fg=self.SUCCESS_COLOR)
    
    def toggle_contours(self):
        self.show_contours = not self.show_contours
        if self.show_contours:
            self.contour_indicator.config(text="ON", fg=self.SUCCESS_COLOR)
            self.contour_btn.config(relief=tk.SUNKEN, bg=self.PRIMARY_COLOR, fg=self.BG_DARK)
            self.status_label.config(text="Contours: ON (shows when hand detected)", fg=self.SUCCESS_COLOR)
        else:
            self.contour_indicator.config(text="OFF", fg=self.ACCENT_COLOR)
            self.contour_btn.config(relief=tk.RAISED, bg=self.BG_LIGHTER, fg=self.TEXT_PRIMARY)
            self.status_label.config(text="Contours: OFF", fg=self.TEXT_SECONDARY)
    
    def update_display(self):
        self.text_display.config(state=tk.NORMAL)
        self.text_display.delete(1.0, tk.END)
        self.text_display.insert(1.0, self.sentence)
        self.text_display.config(state=tk.NORMAL)
    
    def update_suggestions(self):
        if not self.current_word:
            for btn in self.suggestion_buttons:
                btn.config(text="---", state=tk.DISABLED, bg=self.BG_LIGHTER, fg=self.TEXT_SECONDARY)
            self.suggestions = []
            return
        self.suggestions = get_word_suggestions(self.current_word, self.hybrid_predictor, num_suggestions=3)
        for i, btn in enumerate(self.suggestion_buttons):
            if i < len(self.suggestions):
                btn.config(text=self.suggestions[i], state=tk.NORMAL, 
                          bg=self.SECONDARY_COLOR, fg=self.BG_DARK)
            else:
                btn.config(text="---", state=tk.DISABLED, bg=self.BG_LIGHTER, fg=self.TEXT_SECONDARY)
    
    def select_suggestion(self, index):
        if index < len(self.suggestions):
            selected_word = self.suggestions[index]
            self.add_word(selected_word)
            self.status_label.config(text=f"✓ Selected: {selected_word}", fg=self.SUCCESS_COLOR)
    
    def on_closing(self):
        self.running = False
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = SignLanguageApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()