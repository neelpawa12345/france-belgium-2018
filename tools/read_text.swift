// read_text.swift - tiny Mac helper used by 09_find_key_moments.py
//
// Reads image file paths from standard input (one per line) and prints
// "path<TAB>text | text ..." for each image, using Apple's built-in Vision
// text recognition. Script 09 builds it for you the first time with:
//   swiftc -O tools/read_text.swift -o data/read_text
import Foundation
import Vision
import AppKit

while let path = readLine() {
    guard let img = NSImage(contentsOfFile: path),
          let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
        print("\(path)\t"); continue
    }
    let req = VNRecognizeTextRequest()
    req.recognitionLevel = .accurate
    req.usesLanguageCorrection = false
    try? VNImageRequestHandler(cgImage: cg, options: [:]).perform([req])
    let texts = (req.results ?? []).compactMap { $0.topCandidates(1).first?.string }
    print("\(path)\t\(texts.joined(separator: " | "))")
    fflush(stdout)
}
