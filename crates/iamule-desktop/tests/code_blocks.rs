//! The height of the code blocks of an answer, measured with the real text layout (the
//! testing backend's is made up), so with a platform of its own.

use std::rc::Rc;

use i_slint_backend_testing::ElementHandle;
use iamule_desktop::bridge::Models;
use iamule_desktop::chat::Event;
use iamule_desktop::chats::ChatStore;
use iamule_desktop::session::ChatSession;
use iamule_desktop::{AppWindow, Page};
use slint::platform::software_renderer::{MinimalSoftwareWindow, RepaintBufferType};
use slint::platform::{Platform, WindowAdapter};
use slint::{ComponentHandle, PlatformError, Rgb8Pixel};

struct Screen(Rc<MinimalSoftwareWindow>);

impl Platform for Screen {
    fn create_window_adapter(&self) -> Result<Rc<dyn WindowAdapter>, PlatformError> {
        Ok(self.0.clone())
    }
}

#[test]
fn a_code_block_is_as_tall_as_its_wrapped_text_at_any_width() {
    let screen = MinimalSoftwareWindow::new(RepaintBufferType::NewBuffer);
    slint::platform::set_platform(Box::new(Screen(screen.clone()))).unwrap();
    let window = AppWindow::new().unwrap();
    iamule_desktop::i18n::select("es");
    window.show().unwrap();
    window.set_page(Page::Home);
    let chats = tempfile::tempdir().unwrap();
    let store = ChatStore::beside(&chats.path().join("identity.key"));
    let mut session = ChatSession::new(store, 1_765_000_000_000);
    let long = "(technology AND networking) AND (technology AND computer_security) NOT \
                (technology AND networking AND network_services)";
    let (generation, _) = session.send(long, 10).unwrap();
    let answer = format!(
        "```\nshort\n```\n```\n{long}\n```\n```\n{}\n```\n```\nlast\n```",
        "x".repeat(300)
    );
    let models = Models::attach(&window, iamule_control::API_HTTP);
    // Piece by piece and drawn in between, as it is written: a block first holds less
    // than one line and then grows.
    screen.set_size(slint::PhysicalSize::new(1920, 1200));
    let mut pixels = vec![Rgb8Pixel::default(); 1920 * 1200];
    for piece in answer.split_inclusive([' ', 'x']) {
        session.on_event(generation, Event::Text(piece.into()), 11);
        models.show_chat(&window, &session, None, None, 11, &Default::default());
        slint::platform::update_timers_and_animations();
        screen.draw_if_needed(|renderer| {
            renderer.render(&mut pixels, 1920);
        });
    }
    session.on_event(generation, Event::Done, 12);
    models.show_chat(&window, &session, None, None, 12, &Default::default());
    // Wide, narrow and wide again: what a resized window does.
    for width in [1920, 960, 1920] {
        screen.set_size(slint::PhysicalSize::new(width, 1200));
        let mut pixels = vec![Rgb8Pixel::default(); width as usize * 1200];
        for _ in 0..2 {
            slint::platform::update_timers_and_animations();
            screen.request_redraw();
            screen.draw_if_needed(|renderer| {
                renderer.render(&mut pixels, width as usize);
            });
        }
        let blocks: Vec<(f32, f32)> = ElementHandle::find_by_accessible_label(&window, "Código")
            .map(|block| (block.absolute_position().y, block.size().height))
            .collect();
        let [short, two_lines, one_word, last] = blocks[..] else {
            panic!("four blocks: {blocks:?}");
        };
        assert!(
            two_lines.1 >= 1.8 * short.1 && one_word.1 >= 2.7 * short.1,
            "{width} wide: {blocks:?}"
        );
        // From the end of each text to the start of the next: the box's padding and the
        // next one's header, the same however many lines the text takes.
        let gap = |a: (f32, f32), b: (f32, f32)| b.0 - (a.0 + a.1);
        for next in [gap(two_lines, one_word), gap(one_word, last)] {
            assert!(
                (next - gap(short, two_lines)).abs() <= 1.0,
                "{width} wide, the box is not as tall as its text: {blocks:?}"
            );
        }
    }
}
