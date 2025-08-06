import cv2

# Inisialisasi detektor wajah
face_ref = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Buka kamera (0 untuk default webcam, 1 untuk kamera eksternal jika ada)
camera = cv2.VideoCapture(1)

# Fungsi untuk mendeteksi wajah
def detect_faces(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_ref.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(150, 150))
    return faces

# Fungsi untuk menggambar kotak dan teks pada wajah
def draw_boxes(frame):
    faces = detect_faces(frame)
    
    # Tampilkan jumlah wajah
    face_count = len(faces)
    cv2.putText(frame, f"Face Count: {face_count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, f"Face Count: {face_count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 3, cv2.LINE_AA)

    for (x, y, w, h) in faces:
        # Gambar kotak wajah
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 3)

        # Teks di tengah atas kotak
        text = "< Face Detected >"
        text_size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        text_width = text_size[0]
        text_x = x + (w - text_width) // 2
        text_y = y - 10 if y - 10 > 20 else y + 20

        cv2.putText(frame, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2, cv2.LINE_AA)

# Fungsi untuk menutup kamera dan keluar
def close_camera():
    camera.release()
    cv2.destroyAllWindows()
    exit()

# Fungsi utama untuk menampilkan video
def main():
    while True:
        ret, frame = camera.read()
        if not ret:
            print("Gagal membaca dari kamera.")
            break

        draw_boxes(frame)
        cv2.imshow("Dims Face Detection 😎", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            close_camera()

if __name__ == "__main__":
    main()