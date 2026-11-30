fn main() {
    println!("cargo:rerun-if-changed=assets/icons/phasic.ico");

    #[cfg(windows)]
    {
        if std::env::var_os("CARGO_CFG_WINDOWS").is_some() {
            let mut res = winresource::WindowsResource::new();
            res.set_icon("assets/icons/phasic.ico");
            res.set("ProductName", "Phasic");
            res.set("FileDescription", "Phasic Biosignal Viewer & Live LSL Workspace");
            res.set("LegalCopyright", "Copyright 2026 Phasic Contributors (Apache-2.0)");
            if let Err(e) = res.compile() {
                eprintln!("cargo:warning=failed to embed Windows resource: {e}");
            }
        }
    }
}
