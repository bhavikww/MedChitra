import Foundation
import Vision
import AppKit

guard CommandLine.arguments.count >= 2 else {
    fputs("Usage: macos_ocr <image_path>\n", stderr)
    exit(1)
}

let path = CommandLine.arguments[1]
guard let img = NSImage(contentsOfFile: path),
      let tiff = img.tiffRepresentation,
      let rep = NSBitmapImageRep(data: tiff),
      let cg = rep.cgImage else {
    fputs("Failed to load image: \(path)\n", stderr)
    exit(2)
}

let req = VNRecognizeTextRequest()
req.recognitionLevel = .accurate
req.usesLanguageCorrection = true

let handler = VNImageRequestHandler(cgImage: cg, options: [:])
try handler.perform([req])

let lines: [String] = (req.results ?? []).compactMap { obs in
    obs.topCandidates(1).first?.string
}

let jsonData = try JSONSerialization.data(withJSONObject: lines, options: [])
if let out = String(data: jsonData, encoding: .utf8) {
    print(out)
}
